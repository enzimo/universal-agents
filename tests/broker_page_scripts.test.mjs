// The scripts of the broker's pages with forms (secure_tool_broker/sign_in_pages.py,
// model_key_page.py, team_export_page.py, x_sign_in.py), run against a small
// stand-in page. They are the page's behaviour a person meets: a destructive
// button asks once more, a form shows it is running and cannot be sent twice, a
// page's own check stops a submission that cannot work, and a waiting page says
// when the broker stops answering.
//
// tests/test_broker_and_status_ui_usability.py writes the scripts the pages
// really send into a JSON file and runs this file with its path in
// UA_BROKER_PAGE_SCRIPTS, so the scripts tested here are never a copy.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const SCRIPTS_PATH = process.env.UA_BROKER_PAGE_SCRIPTS || "";
const SCRIPTS = SCRIPTS_PATH ? JSON.parse(readFileSync(SCRIPTS_PATH, "utf8")) : null;
const TYPED_SECRET = "typed-secret-value-0001";

// -- a stand-in page: just the DOM the scripts use --------------------------------------

function dataName(property) {
  return "data-" + property.replace(/[A-Z]/g, (letter) => "-" + letter.toLowerCase());
}

const FLAGS = { hidden: "hidden", disabled: "disabled", required: "required", checked: "checked", readOnly: "readonly" };

class Element {
  constructor(page, tag, attributes = {}, children = []) {
    this.page = page;
    this.tagName = tag.toUpperCase();
    this.attributes = { ...attributes };
    this.children = [];
    this.parentElement = null;
    this.listeners = {};
    this.textContent = attributes.text || "";
    delete this.attributes.text;
    this.value = "";
    this.style = {};
    const element = this;
    this.dataset = new Proxy(
      {},
      {
        get: (_target, property) => element.attributes[dataName(String(property))],
        set: (_target, property, value) => {
          element.attributes[dataName(String(property))] = String(value);
          return true;
        },
        deleteProperty: (_target, property) => {
          delete element.attributes[dataName(String(property))];
          return true;
        },
      },
    );
    for (const child of children) this.appendChild(child);
  }
  get id() {
    return this.attributes.id || "";
  }
  get className() {
    return this.attributes.class || "";
  }
  set className(value) {
    this.attributes.class = value;
  }
  getAttribute(name) {
    return name in this.attributes ? this.attributes[name] : null;
  }
  setAttribute(name, value) {
    this.attributes[name] = String(value);
  }
  hasAttribute(name) {
    return name in this.attributes;
  }
  appendChild(child) {
    child.parentElement = this;
    this.children.push(child);
    return child;
  }
  insertAdjacentElement(_where, element) {
    const siblings = this.parentElement.children;
    element.parentElement = this.parentElement;
    siblings.splice(siblings.indexOf(this) + 1, 0, element);
    return element;
  }
  addEventListener(type, listener) {
    (this.listeners[type] ||= []).push(listener);
  }
  // Runs the listeners in the order they were added, as a browser does.
  dispatch(type, properties = {}) {
    const event = {
      type,
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
      ...properties,
    };
    for (const listener of this.listeners[type] || []) listener(event);
    return event;
  }
  focus() {
    this.page.focused = this;
  }
  getBoundingClientRect() {
    return { width: 96.4 };
  }
  matches(selector) {
    return selector.split(",").some((part) => matchesCompound(this, part.trim()));
  }
  closest(selector) {
    for (let element = this; element; element = element.parentElement) {
      if (element.matches(selector)) return element;
    }
    return null;
  }
  descendants() {
    return this.children.flatMap((child) => [child, ...child.descendants()]);
  }
  querySelectorAll(selector) {
    return this.descendants().filter((element) => element.matches(selector));
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}
for (const [property, attribute] of Object.entries(FLAGS)) {
  Object.defineProperty(Element.prototype, property, {
    get() {
      return attribute in this.attributes;
    },
    set(on) {
      if (on) this.attributes[attribute] = "";
      else delete this.attributes[attribute];
    },
  });
}

// tag, .class, [name], [name=value], [name="value"] and :not(...) in one compound selector.
function matchesCompound(element, selector) {
  let rest = selector;
  const tag = /^[a-z]+/.exec(rest);
  if (tag) {
    if (element.tagName !== tag[0].toUpperCase()) return false;
    rest = rest.slice(tag[0].length);
  }
  while (rest) {
    let found = /^\.([\w-]+)/.exec(rest);
    if (found) {
      if (!element.className.split(/\s+/).includes(found[1])) return false;
    } else if ((found = /^\[([\w-]+)(?:=("?)([^\]"]*)\2)?\]/.exec(rest))) {
      if (!element.hasAttribute(found[1])) return false;
      if (found[3] !== undefined && element.getAttribute(found[1]) !== found[3]) return false;
    } else if ((found = /^:not\(([^)]+)\)/.exec(rest))) {
      if (matchesCompound(element, found[1])) return false;
    } else {
      throw new Error(`The stand-in page does not understand the selector ${selector}`);
    }
    rest = rest.slice(found[0].length);
  }
  return true;
}

// A page with `<main>`, manual timers, and a record of where it navigated.
function makePage({ hash = "", clipboard = null, fetch = null } = {}) {
  const page = { focused: null, timers: [], lastTimer: 0, replaced: [], reloads: 0 };
  page.el = (tag, attributes, children) => new Element(page, tag, attributes, children);
  page.main = page.el("main");
  page.root = page.el("html", {}, [page.main]);
  page.document = {
    querySelector: (selector) => page.root.querySelector(selector),
    querySelectorAll: (selector) => page.root.querySelectorAll(selector),
    getElementById: (id) => page.root.descendants().find((element) => element.id === id) || null,
    createElement: (tag) => page.el(tag),
    body: page.main,
  };
  page.window = {
    location: {
      hash,
      pathname: "/auth/team/v1.page",
      search: "?view=card",
      href: "https://broker.example.test/auth/team/v1.page?view=card",
      replace: (address) => page.replaced.push(address),
      reload: () => {
        page.reloads += 1;
      },
    },
    setTimeout: (callback, delay) => {
      page.lastTimer += 1;
      page.timers.push({ id: page.lastTimer, callback, delay });
      return page.lastTimer;
    },
    clearTimeout: (id) => {
      page.timers = page.timers.filter((timer) => timer.id !== id);
    },
    addEventListener: () => {},
    open: () => {},
  };
  page.run = (...scripts) => {
    for (const script of scripts) {
      vm.runInNewContext(script, {
        document: page.document,
        window: page.window,
        navigator: { clipboard },
        fetch,
        URL,
        Number,
        String,
        Math,
        decodeURIComponent,
      });
    }
  };
  // Run the waiting timers, oldest first; a timer may add another, which waits for the next run.
  page.runTimers = () => {
    const due = page.timers;
    page.timers = [];
    for (const timer of due) timer.callback();
  };
  return page;
}

// Let the promises a script awaits settle.
const settled = () => new Promise((resolve) => setImmediate(resolve));

// A form with one submit button, as the pages render it.
function addForm(page, { buttonAttributes = {}, label = "Save", extra = [] } = {}) {
  const button = page.el("button", { type: "submit", text: label, ...buttonAttributes });
  const form = page.el("form", { method: "post" }, [...extra, button]);
  page.main.appendChild(form);
  return { form, button };
}

// What a browser does with a press on a submit button: the click, then the form's submission.
function press(form, button) {
  const click = button.dispatch("click");
  if (click.defaultPrevented) return { click, submit: null };
  return { click, submit: form.dispatch("submit", { submitter: button }) };
}

// A field whose value must not be read: every read is recorded.
function watchedField(page, attributes) {
  const field = page.el("input", attributes);
  const reads = [];
  Object.defineProperty(field, "value", {
    get() {
      reads.push("value");
      return TYPED_SECRET;
    },
    set() {},
  });
  return { field, reads };
}

const suite = SCRIPTS ? test : test.skip;

// -- every form: confirm once more, busy, result focus ------------------------------------

suite("a destructive button asks once more on the same button, and Escape keeps things as they are", () => {
  const page = makePage();
  const { form, button } = addForm(page, {
    label: "Remove",
    buttonAttributes: {
      "data-confirm-label": "Confirm Remove",
      "data-busy-label": "Removing…",
      "aria-label": "Remove the key for api.example.test",
    },
  });
  page.run(SCRIPTS.shared);

  const first = press(form, button);
  assert.equal(first.submit, null, "the first press sends nothing");
  assert.equal(button.textContent, "Confirm Remove");
  assert.equal(button.getAttribute("aria-label"), "Confirm Remove: Remove the key for api.example.test");
  assert.equal(button.dataset.confirmArmed, "1");
  const live = page.main.querySelector(".visually-hidden[role=status]");
  assert.match(live.textContent, /select the button again to go ahead, or press Escape/);

  button.dispatch("keydown", { key: "Escape" });
  assert.equal(button.textContent, "Remove");
  assert.equal(button.getAttribute("aria-label"), "Remove the key for api.example.test");
  assert.equal(button.dataset.confirmArmed, undefined);
  assert.equal(live.textContent, "Nothing was changed.");

  // Asked again and left alone: it goes back by itself.
  press(form, button);
  assert.equal(button.textContent, "Confirm Remove");
  page.runTimers();
  assert.equal(button.textContent, "Remove");

  // Two presses send the form once, and it then shows that it is running.
  press(form, button);
  const second = press(form, button);
  assert.ok(second.submit && !second.submit.defaultPrevented);
  assert.equal(button.textContent, "Removing…");
  assert.equal(button.getAttribute("aria-busy"), "true");
  assert.equal(button.disabled, true);
  page.runTimers();
  assert.equal(button.textContent, "Removing…", "the confirm timer does not undo the busy label");
});

suite("a sent form is busy and no other form on the page can be sent meanwhile", () => {
  const page = makePage();
  const progress = page.el("p", { "data-form-progress": "", hidden: "" });
  const { form, button } = addForm(page, { label: "Test and Save", buttonAttributes: { "data-busy-label": "Testing…" }, extra: [progress] });
  const other = addForm(page, { label: "Close" });

  page.run(SCRIPTS.shared);
  const { submit } = press(form, button);

  assert.equal(submit.defaultPrevented, false, "the form is still sent");
  assert.equal(button.textContent, "Testing…");
  assert.equal(button.getAttribute("aria-busy"), "true");
  assert.equal(button.style.minWidth, "97px", "the button keeps its width when its label changes");
  assert.equal(progress.hidden, false, "the note about what it waits for is shown");
  assert.equal(other.button.disabled, true);
  assert.equal(other.button.getAttribute("aria-busy"), null, "only the pressed button is marked busy");
  assert.equal(other.button.textContent, "Close");
});

suite("a button without a label of its own says Working", () => {
  const page = makePage();
  const { form, button } = addForm(page);
  page.run(SCRIPTS.shared);
  press(form, button);
  assert.equal(button.textContent, SCRIPTS.busy_label);
});

suite("a submission the page's own check stopped leaves every button ready", () => {
  const page = makePage();
  const { form, button } = addForm(page);
  // A page's check is added first (sign_in_pages.page_extras), so it runs first.
  form.addEventListener("submit", (event) => event.preventDefault());
  page.run(SCRIPTS.shared);

  press(form, button);

  assert.equal(button.disabled, false);
  assert.equal(button.getAttribute("aria-busy"), null);
  assert.equal(button.textContent, "Save");
});

suite("the result of the form the address names gets the keyboard focus", () => {
  const page = makePage({ hash: "#key-form" });
  const hiddenAlert = page.el("p", { role: "alert", hidden: "" });
  const result = page.el("p", { class: "status status-success", role: "status", text: "The key works." });
  const waiting = page.el("p", { class: "status", role: "status", hidden: "", "data-form-progress": "" });
  page.main.appendChild(page.el("section", { id: "key-form" }, [hiddenAlert, result, waiting]));
  page.main.appendChild(page.el("section", { id: "endpoints" }, [page.el("p", { role: "alert", text: "elsewhere" })]));

  page.run(SCRIPTS.shared);

  assert.equal(page.focused, result);
  assert.equal(result.getAttribute("tabindex"), "-1");
});

suite("a page opened without a form's address moves the focus nowhere", () => {
  const page = makePage();
  page.main.appendChild(page.el("section", { id: "key-form" }, [page.el("p", { role: "alert", text: "A standing warning" })]));
  page.run(SCRIPTS.shared);
  assert.equal(page.focused, null);
});

suite("a copy button shows only where the browser can copy, and says whether it copied", async () => {
  const copied = [];
  const build = (clipboard) => {
    const page = makePage({ clipboard });
    const button = page.el("button", { type: "button", "data-copy-text": "exports/team.uatransfer", hidden: "" });
    const feedback = page.el("span", { "data-copy-feedback": "" });
    page.main.appendChild(page.el("p", {}, [button, feedback]));
    page.run(SCRIPTS.shared);
    return { button, feedback };
  };

  const without = build(null);
  assert.equal(without.button.hidden, true, "no dead button where copying is impossible");

  const works = build({ writeText: async (text) => copied.push(text) });
  assert.equal(works.button.hidden, false);
  works.button.dispatch("click");
  await settled();
  assert.deepEqual(copied, ["exports/team.uatransfer"]);
  assert.equal(works.feedback.textContent, "Copied.");

  const refused = build({
    writeText: async () => {
      throw new Error("NotAllowedError");
    },
  });
  refused.button.dispatch("click");
  await settled();
  assert.match(refused.feedback.textContent, /did not allow the copy\. Select the text and copy it yourself\./);
});

suite("a masked field says when Caps Lock is on without reading what was typed", () => {
  const page = makePage();
  const { field, reads } = watchedField(page, { type: "password", id: "passphrase" });
  page.main.appendChild(page.el("div", { class: "secret-input-row" }, [field]));
  page.run(SCRIPTS.shared);
  const hint = page.main.querySelector(".field-feedback");

  field.dispatch("keydown", { getModifierState: (key) => key === "CapsLock" });
  assert.equal(hint.textContent, "Caps Lock is on.");
  assert.equal(hint.getAttribute("role"), "status");
  field.dispatch("keyup", { getModifierState: () => false });
  assert.equal(hint.textContent, "");
  field.dispatch("keydown", { getModifierState: () => true });
  field.dispatch("blur");
  assert.equal(hint.textContent, "");
  assert.deepEqual(reads, [], "the shared script never reads a masked field");
});

// -- /upgrade: the passphrase form --------------------------------------------------------

function passphrasePage() {
  const page = makePage();
  const problem = page.el("p", { role: "alert", "data-passphrase-problem": "", hidden: "" });
  const first = page.el("input", { type: "password", id: "passphrase", minlength: "12" });
  const again = page.el("input", { type: "password", id: "passphrase_again" });
  const lengthNote = page.el("p", { "data-passphrase-length": "" });
  const matchNote = page.el("p", { "data-passphrase-match": "" });
  const button = page.el("button", { type: "submit", text: "Export the Team", "data-busy-label": "Exporting…" });
  const form = page.el("form", { method: "post" }, [first, lengthNote, again, matchNote, button]);
  page.main.appendChild(problem);
  page.main.appendChild(form);
  // The order of sign_in_pages.page_extras: the page's check, then the shared script.
  page.run(SCRIPTS.passphrase, SCRIPTS.shared);
  const type = (field, value) => {
    field.value = value;
    field.dispatch("input");
  };
  return { page, problem, first, again, lengthNote, matchNote, button, form, type };
}

suite("the passphrase form says in words whether the passphrase is long enough and whether the two match", () => {
  const { first, again, lengthNote, matchNote, type } = passphrasePage();

  type(first, "short");
  assert.equal(lengthNote.textContent, "Too short: use at least 12 characters.");
  assert.equal(lengthNote.dataset.state, "bad");
  type(first, "correct horse battery");
  assert.equal(lengthNote.textContent, "Long enough.");

  type(again, "correct ho");
  assert.equal(matchNote.textContent, "", "still typing the same passphrase is not a mismatch");
  assert.equal(again.getAttribute("aria-invalid"), "false");
  type(again, "correct hx");
  assert.equal(matchNote.textContent, "The two passphrases are different.");
  assert.equal(again.getAttribute("aria-invalid"), "true");
  type(again, "correct horse battery");
  assert.equal(matchNote.textContent, "The two passphrases match.");
  assert.equal(again.getAttribute("aria-invalid"), "false");
});

suite("two different passphrases are not sent, so both fields keep what was typed", () => {
  const { page, problem, first, again, button, form, type } = passphrasePage();
  type(first, "correct horse battery");
  type(again, "correct horse batterx");

  const { submit } = press(form, button);

  assert.equal(submit.defaultPrevented, true);
  assert.equal(problem.hidden, false);
  assert.equal(problem.textContent, SCRIPTS.passphrases_differ_message);
  assert.equal(page.focused, again);
  assert.equal(button.disabled, false, "the button stays ready for the corrected passphrase");
  assert.equal(button.textContent, "Export the Team");
  assert.equal(first.value, "correct horse battery");

  type(again, "correct horse battery");
  assert.equal(problem.hidden, true, "the failure goes once it is corrected");
  const sent = press(form, button);
  assert.equal(sent.submit.defaultPrevented, false);
  assert.equal(button.textContent, "Exporting…");
  assert.equal(button.disabled, true);
});

// -- the X sign-in: the pasted address ------------------------------------------------------

function pastedAddressPage() {
  const page = makePage();
  const input = page.el("textarea", { id: "redirect_url", "data-x-callback-address": "" });
  const feedback = page.el("p", { "data-x-callback-feedback": "" });
  const button = page.el("button", { type: "submit", text: "Finish Sign-In", "data-busy-label": "Finishing…" });
  const form = page.el("form", { method: "post" }, [input, feedback, button]);
  page.main.appendChild(form);
  page.run(SCRIPTS.pasted_address, SCRIPTS.shared);
  const paste = (value) => {
    input.value = value;
    input.dispatch("input");
  };
  return { page, input, feedback, button, form, paste };
}

suite("a half-copied X address is stopped in the page, where it costs nothing", () => {
  for (const [address, expected] of [
    ["not an address", /not a full address/],
    ["http://localhost:8080/callback", /Part of this address is missing/],
    ["http://localhost:8080/callback?state=abc", /Part of this address is missing/],
    ["http://localhost:8080/callback?code=abc", /Part of this address is missing/],
  ]) {
    const { page, input, feedback, button, form, paste } = pastedAddressPage();
    paste(address);
    assert.match(feedback.textContent, expected, address);
    assert.equal(input.getAttribute("aria-invalid"), "true");

    const { submit } = press(form, button);
    assert.equal(submit.defaultPrevented, true, address);
    assert.equal(page.focused, input);
    assert.equal(button.disabled, false);
  }
});

suite("a whole X address, approved or refused by X, is sent to the broker", () => {
  for (const address of [
    "http://localhost:8080/callback?state=abc&code=def",
    "  https://broker.example.test/auth/x/callback?code=def&state=abc  ",
    "http://localhost:8080/callback?state=abc&error=access_denied",
  ]) {
    const { input, feedback, button, form, paste } = pastedAddressPage();
    paste(address);
    assert.equal(feedback.textContent, "");
    assert.equal(input.getAttribute("aria-invalid"), "false");

    const { submit } = press(form, button);
    assert.equal(submit.defaultPrevented, false, address);
    assert.equal(button.textContent, "Finishing…");
  }
});

// -- /auth model: the key form ----------------------------------------------------------------

suite("ticking that an endpoint needs no key turns the key field off; otherwise a key is asked for", () => {
  const page = makePage();
  const key = page.el("input", { type: "password", id: "key-key", "data-model-key-key": "1" });
  const reveal = page.el("button", { type: "button", "data-secret-toggle": "", "aria-controls": "key-key" });
  const noKey = page.el("input", { type: "checkbox", "data-model-key-no-key": "" });
  const address = page.el("input", { "data-model-key-field": "base-url" });
  address.value = "https://models.example.test/v1";
  const progress = page.el("p", {
    "data-model-key-progress": "",
    "data-form-progress": "",
    hidden: "",
    text: "Sending one test request to the endpoint.",
  });
  const button = page.el("button", { type: "submit", text: "Test and Save", "data-busy-label": "Testing…" });
  const form = page.el("form", { method: "post" }, [progress, address, key, reveal, noKey, button]);
  page.main.appendChild(form);

  page.run(SCRIPTS.model_key, SCRIPTS.shared);
  assert.equal(key.required, true, "a missing key is caught before the form is sent");
  assert.equal(key.disabled, false);

  key.value = "sk-half-typed";
  noKey.checked = true;
  noKey.dispatch("change");
  assert.equal(key.disabled, true);
  assert.equal(key.required, false);
  assert.equal(key.value, "", "a half-typed key is not kept beside 'needs no key'");
  assert.equal(reveal.disabled, true);

  noKey.checked = false;
  noKey.dispatch("change");
  assert.equal(key.disabled, false);
  assert.equal(key.required, true);

  press(form, button);
  assert.equal(progress.hidden, false);
  assert.equal(progress.textContent, "Sending one test request to https://models.example.test/v1.");
  assert.equal(button.textContent, "Testing…");
});

suite("a failed test of an endpoint without a key shows the box still ticked", () => {
  const page = makePage();
  const key = page.el("input", { type: "password", id: "key-key", "data-model-key-key": "1" });
  const noKey = page.el("input", { type: "checkbox", "data-model-key-no-key": "", checked: "" });
  page.main.appendChild(page.el("form", { method: "post" }, [key, noKey]));
  page.run(SCRIPTS.model_key);
  assert.equal(key.disabled, true);
  assert.equal(key.required, false);
});

// -- the waiting pages -----------------------------------------------------------------------

function answer(status, payload) {
  return { status, ok: status >= 200 && status < 300, json: async () => payload };
}

suite("the export's waiting page says when the broker stops answering, and shows the outcome when it ends", async () => {
  const answers = [];
  const page = makePage({
    fetch: async () => {
      const next = answers.shift();
      if (next instanceof Error) throw next;
      return next;
    },
  });
  const problem = page.el("p", { "data-export-wait-problem": "" });
  page.main.appendChild(problem);
  page.run(SCRIPTS.export_wait);
  const check = async (next) => {
    answers.push(next);
    page.runTimers();
    await settled();
  };

  await check(new Error("network"));
  await check(answer(502, {}));
  assert.equal(problem.textContent, "", "two missed checks are not yet worth a word");
  await check(new Error("network"));
  assert.match(problem.textContent, /did not answer the last checks\. An export that started keeps running/);

  await check(answer(200, { status: SCRIPTS.exporting_status }));
  assert.equal(problem.textContent, "", "the word goes when the broker answers again");
  assert.deepEqual(page.replaced, []);

  await check(answer(200, { status: "success" }));
  assert.deepEqual(page.replaced, ["/auth/team/v1.page?view=card"], "the result loads in the same view");
  assert.equal(page.timers.length, 0, "it stops checking");
});

suite("the export's waiting page loads again when its page is gone, so it says why", async () => {
  for (const status of [404, 410]) {
    const page = makePage({ fetch: async () => answer(status, {}) });
    page.run(SCRIPTS.export_wait);
    page.runTimers();
    await settled();
    assert.deepEqual(page.replaced, ["/auth/team/v1.page?view=card"]);
  }
});

suite("a sign-in page says the broker is silent only when it stays silent", async () => {
  const answers = [new Error("network")];
  const page = makePage({
    fetch: async () => {
      const next = answers.shift();
      if (next instanceof Error) throw next;
      return next;
    },
  });
  const status = page.el("div", {
    id: "broker-auth-status",
    "data-markdown": "Waiting for you to approve the sign-in on X.",
    "data-restart-command": "/link cli:x",
  });
  page.main.appendChild(status);
  page.run(SCRIPTS.sign_in_wait);
  const check = async (next) => {
    answers.push(next);
    page.runTimers();
    await settled();
  };

  await settled();
  assert.equal(status.textContent, "", "one missed check changes nothing");
  await check(new Error("network"));
  assert.match(status.textContent, /The secure broker did not answer.*It checks again every few seconds; keep this page open\./);

  await check(answer(200, { status: "pending", message: "Waiting for you to approve the sign-in on X." }));
  assert.equal(status.textContent, "Waiting for you to approve the sign-in on X.");
  await check(new Error("network"));
  assert.equal(status.textContent, "Waiting for you to approve the sign-in on X.", "the count starts again after an answer");

  await check(answer(410, {}));
  assert.equal(status.textContent, "This sign-in page is no longer available. Start again with /link cli:x.");
  assert.equal(page.timers.length, 0, "it stops checking");
});

suite("a finished sign-in loads its page again even when a form's result left its id in the address", async () => {
  // Going to the same address with its "#<form-id>" would only scroll, and the page would stay as it is.
  const page = makePage({
    hash: "#x-paste-form",
    fetch: async () => answer(200, { status: "success", message: "Signed in to X as @alice_x." }),
  });
  page.main.appendChild(page.el("div", { id: "broker-auth-status", "data-markdown": "Waiting." }));

  page.run(SCRIPTS.sign_in_wait);
  await settled();

  assert.deepEqual(page.replaced, ["/auth/team/v1.page?view=card"], "no fragment, and the card view is kept");
  assert.equal(page.timers.length, 0);
});
