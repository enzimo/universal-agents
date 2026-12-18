# Legal Compliance and Risk Audit

Use this guide when designing, modifying, or auditing code in this repository.
It establishes the baseline legal compliance expectations for US deployments and
the warning-only process for European laws.

> This checklist helps catch common technical and operational compliance gaps
> early. It is not legal advice; confirm legal text, edge cases, and
> jurisdiction-specific obligations with qualified counsel before launch.

## Jurisdiction policy

### US deployments (required)
- Adhere to all applicable US federal and state legal requirements for features
  built or deployed here.
- Do not leave known US legal compliance gaps unresolved in code. Implement the
  required technical safeguards (such as consent gates, disclosures, or
  unsubscribe controls) as part of the change or audit fix.
- When compliance requires an operational or legal step outside the codebase
  (such as registering a DMCA designated agent with the U.S. Copyright Office or
  reviewing policy text), call it out clearly to the user as a launch blocker
  and include any needed in-app placeholders or configuration hooks.

### European laws (warn and log; do not auto-fix)
- Watch for changes or existing code that may violate European laws (such as
  GDPR or the ePrivacy Directive).
- When you spot a potential European compliance risk:
  1. Warn the user clearly in plain language.
  2. Log the finding in `TODO.md` under `Deferred work` (or in a project-specific
     compliance log if this repo uses one).
  3. **Do not automatically modify the code to fix European-only issues** unless
     the user explicitly asks you to.
- If an issue violates both US and European law, fix what is required for US
  compliance and warn and log any stricter European-only requirement separately.

## Baseline 6-point legal risk audit

Audit the codebase against these six risks whenever asked for a legal review,
before a public launch, or when touching signup, frontend assets, analytics,
email, billing, or user uploads:

| Risk area | Law / Scope | What to check in the codebase | Required action |
|---|---|---|---|
| **Age gate at signup** | COPPA (US) | Account signup and onboarding flows collect personal information without an age gate or age-screening step where children under 13 could sign up (or where the product serves children or mixed audiences). | **Fix for US:** Add appropriate age-gating or eligibility verification and block underage collection unless a COPPA-compliant parental consent flow is implemented. |
| **Externally hosted fonts (e.g., Google Fonts)** | GDPR (Europe) | Fonts or similar third-party assets are loaded from external servers (such as `fonts.googleapis.com` / `fonts.gstatic.com`), exposing visitor IP addresses without prior consent instead of being self-hosted. | **Warn and log:** Notify the user and log the finding. Do not switch to self-hosting automatically unless asked. |
| **Session replay recording inputs without consent** | CIPA (US / California) | Session replay, heatmaps, keystroke capture, or third-party tracking scripts record user inputs, form fields, or communications without prior informed consent (and without masking sensitive fields). | **Fix for US:** Gate session replay behind explicit prior consent and mask sensitive input fields, or remove unconsented input recording. |
| **Marketing emails missing unsubscribe or postal address** | CAN-SPAM (US) | Promotional or marketing email templates and sending pipelines omit a clear, working unsubscribe/opt-out link or a valid physical postal address (or use misleading sender/subject headers). | **Fix for US:** Require a functional unsubscribe link and a configured physical postal address in all marketing email templates, and honor opt-outs promptly. |
| **Subscription renewal terms missing next to checkout** | California Automatic Renewal Law (US) | Recurring subscription checkouts fail to display clear, conspicuous auto-renewal terms (billing amount, billing frequency, renewal behavior, and how to cancel) directly next to the checkout or purchase button, or lack affirmative consent and a simple cancellation path. | **Fix for US:** Display plain-language renewal terms immediately adjacent to the checkout button, collect clear affirmative consent, and provide a straightforward cancellation flow. |
| **No registered DMCA agent for user uploads** | DMCA (US) | The product accepts user uploads or user-generated content without a designated DMCA agent registered with the U.S. Copyright Office and publicly accessible copyright/takedown contact details. | **Fix & flag for US:** Ensure the app exposes a public DMCA/takedown notice page or contact configuration, and flag U.S. Copyright Office agent registration to the user as a required pre-launch step. |

## Broader US compliance checks

The six items above are a minimum baseline, not an exhaustive list. When
building or auditing features for US deployments, also watch for other
applicable federal and state requirements relevant to the project, such as:
- State consumer privacy rights and opt-out obligations (for example, CCPA/CPRA
  disclosures, "Do Not Sell or Share" links, and deletion requests where
  applicable).
- Clear privacy policy and terms disclosures before collecting personal data.
- Accessibility basics (such as WCAG/ADA considerations for public-facing UI).
- Accurate pricing, fee disclosures, and truthful product claims.

## How to log European compliance warnings

When logging a potential European legal issue in `TODO.md` (or a dedicated
compliance log), include:
- **Area:** Feature, subsystem, or file paths affected.
- **Law / Risk:** Which European requirement may be affected (for example, GDPR
  third-party font requests exposing visitor IP addresses).
- **Why it was deferred:** Target deployment is US-only (or European compliance
  remediation was not requested).
- **Trigger to revisit:** Before serving or marketing to users in the EEA/UK, or
  when the user approves European compliance work.
- **Suggested fix (for later):** Brief summary of what would change if approved
  (for example, self-host font files or gate loading behind consent).
