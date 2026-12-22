import assert from "node:assert/strict";
import test from "node:test";

import { createAuthentication } from "../assistant_gateway/onboarding_web/assets/chat_authentication.mjs";

function makeElement(tag = "div") {
  return {
    tagName: tag.toUpperCase(),
    hidden: false,
    textContent: "",
    children: [],
    get childElementCount() {
      return this.children.length;
    },
    replaceChildren(...nodes) {
      this.children = [...nodes];
    },
    appendChild(node) {
      this.children.push(node);
      return node;
    },
    classList: {
      toggle() {},
      add() {},
      remove() {},
    },
    setAttribute() {},
  };
}

test("resumeWebChatSession renders the upgrade warning on the login splash screen and hides the login form", async () => {
  globalThis.document = {
    createElement: (tag) => makeElement(tag),
  };

  const authForm = makeElement("form");
  const upgradeWarning = makeElement("div");
  upgradeWarning.hidden = true;
  const upgradeWarningTitle = makeElement("h2");
  const upgradeWarningSummary = makeElement("p");
  const upgradeWarningSteps = makeElement("ol");
  let showedSignIn = 0;

  const auth = createAuthentication({
    authenticationState: {
      upgradeWarning,
      upgradeWarningTitle,
      upgradeWarningSummary,
      upgradeWarningSteps,
    },
    sharedState: { authForm },
    operations: {
      parseApiResponse: async (response) => response.json(),
      showSignIn: () => {
        showedSignIn += 1;
      },
    },
    lifecycle: {
      signal: { aborted: false },
      timeout: () => 1,
      clearTimeout: () => {},
    },
    requestClient: {
      fetch: async () => ({
        status: 200,
        json: async () => ({
          authenticated: false,
          upgrade_required: true,
          upgrade_warning: {
            title: "Run upgrades in order before starting Universal Agents 0.11.0",
            summary: "Your data folder is from 0.9.x.",
            steps: ["Stop 0.11.0.", "Start v0.10.0 first.", "Upgrade to 0.11.0."],
          },
        }),
      }),
    },
  });

  await auth.resumeWebChatSession();

  assert.equal(showedSignIn, 1);
  assert.equal(upgradeWarning.hidden, false);
  assert.equal(authForm.hidden, true);
  assert.equal(upgradeWarningTitle.textContent, "Run upgrades in order before starting Universal Agents 0.11.0");
  assert.equal(upgradeWarningSummary.textContent, "Your data folder is from 0.9.x.");
  assert.deepEqual(
    upgradeWarningSteps.children.map((node) => node.textContent),
    ["Stop 0.11.0.", "Start v0.10.0 first.", "Upgrade to 0.11.0."],
  );
});
