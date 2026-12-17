// Published cross-arch modifier evidence (viewer/arch_diff.html): an UNPROVEN
// claim must classify as a WARNING — never as "no data" and never silently
// hidden. A verified claim must surface namespace-scoped absence (renders_as),
// and a missing artifact must degrade to the live-certification behaviour.
// Run: node extra-tests/viewer/viewer_js/modifier_witness.mjs
import { readFileSync } from "node:fs";
import vm from "node:vm";

// arch_diff_logic.js is a plain browser script, so its functions become the context's globals.
const sandbox = { Map, Set };
vm.createContext(sandbox);
vm.runInContext(readFileSync(new URL("../../../sass-isa/viewer/arch_diff_logic.js", import.meta.url), "utf8") + `
globalThis.classify = classifyModifierEvidence;`, sandbox);

const { modifierXarchIndex, modifierXarchLookup, witnessErrorClass,
        witnessRendersAs, classify } = sandbox;

let checks = 0;
const check = (condition, message) => {
  checks++;
  if (!condition) throw new Error(message);
};

const verifiedRow = {
  arch: "sm_103a", op: "REDG", token: "PRIVATE", absent_archs: ["sm_90a", "sm_80"],
  status: "verified", ic_hex: "0".repeat(32), vk: "REDG_R_R",
  oracle_sass: "REDG.PRIVATE R0, [R2]",
  absent: [{ arch: "sm_90a", sass: "RED.E [R2], R0" },
           { arch: "sm_80", sass: "RED.PRIVATE [R2], R0", renders_as: "RED" }],
};
const rejectedRow = {
  arch: "sm_103a", op: "LDSM", token: "M88", absent_archs: ["sm_90a"],
  status: "rejected", ic_hex: "f".repeat(32), vk: "LDSM_R_R",
  error: "sm_90a decodes the same bits identically; owning-SM oracle rejects bits",
};
const inconclusiveRow = {
  arch: "sm_103a", op: "IMAD", token: "WIDE", absent_archs: ["sm_75"],
  status: "inconclusive", error: "no schema source produced a verified witness",
};
const payload = {
  available: true,
  _meta: { status: "incomplete", claims: 3, verified: 1, failed: 2 },
  claims: [verifiedRow, rejectedRow, inconclusiveRow],
};

// ---- index + counts (what the summary line prints) ------------------------
const store = modifierXarchIndex(payload);
check(store.counts.claims === 3, "claim count");
check(store.counts.verified === 1, "verified count");
check(store.counts.rejected === 1, "rejected count");
check(store.counts.inconclusive === 1, "inconclusive count");
check(store.counts.unproven === 2, "unproven = rejected + inconclusive");
check(store.incomplete === true, "_meta.status=incomplete is surfaced");
check(modifierXarchIndex({ available: true, claims: [] }).incomplete === false,
      "a complete artifact is not flagged incomplete");
// A malformed/absent claims array must not throw — it degrades to empty.
check(modifierXarchIndex(null).counts.claims === 0, "null payload → empty store");
check(modifierXarchIndex({ claims: "nope" }).counts.claims === 0,
      "non-array claims → empty store");
check(store.mismatch === false, "no envelope counts ⇒ no disagreement claimed");
check(store.publication === null, "no publication label ⇒ null");

// The server envelope (available/incomplete/publication/counts) is preferred
// where it carries numbers, and a disagreement with the delivered rows is
// reported rather than smoothed over.
const enveloped = modifierXarchIndex({
  available: true, incomplete: true,
  publication: { mode: "incomplete-diagnostic-bundle", verified: 1, rejected: 1,
                 inconclusive: 1, authorized: "owner: publish diagnostics" },
  counts: { claims: 3, verified: 1, rejected: 1, inconclusive: 1, failed: 2 },
  _meta: { status: "incomplete" },
  claims: [verifiedRow, rejectedRow, inconclusiveRow],
});
check(enveloped.incomplete === true, "envelope incomplete flag is honoured");
check(enveloped.publication.mode === "incomplete-diagnostic-bundle",
      "the owner-authorized publication label is kept for display");
check(enveloped.counts.unproven === 2, "envelope counts feed the unproven total");
check(enveloped.mismatch === false, "matching envelope and rows do not disagree");
const shortDelivery = modifierXarchIndex({
  available: true, counts: { claims: 900, verified: 800, rejected: 60, inconclusive: 40 },
  claims: [verifiedRow],
});
check(shortDelivery.mismatch === true,
      "an envelope that declares more claims than were delivered is flagged");
check(shortDelivery.counts.unproven === 100 && shortDelivery.seen.claims === 1,
      "both the declared and the delivered populations stay visible");
check(modifierXarchIndex({ counts: { claims: null, verified: "3" }, claims: [rejectedRow] })
        .counts.claims === 1,
      "non-numeric envelope counts fall back to the delivered rows");

// ---- cohort lookup --------------------------------------------------------
check(modifierXarchLookup(store, "sm_103a", "REDG", "PRIVATE", ["sm_90a"]) === verifiedRow,
      "a claim whose absent cohort is covered by the row matches");
check(modifierXarchLookup(store, "SM_103A", "REDG", "PRIVATE", ["SM_90A"]) === verifiedRow,
      "arch matching is case-insensitive on both sides");
check(modifierXarchLookup(store, "sm_103a", "REDG", "PRIVATE", ["sm_100a"]) === null,
      "an uncovered absent arch is NOT answered from the artifact");
check(modifierXarchLookup(store, "sm_103a", "REDG", "OTHER", []) === null,
      "an unknown token has no published row");
check(modifierXarchLookup(null, "sm_103a", "REDG", "PRIVATE", ["sm_90a"]) === null,
      "no artifact → no published row (degrades to live certification)");
// An unproven row outranks a verified one for the same claim: the warning is
// what must never be hidden.
const mixed = modifierXarchIndex({
  claims: [{ ...verifiedRow, op: "MIX" }, { ...rejectedRow, op: "MIX", token: "PRIVATE",
            absent_archs: ["sm_90a", "sm_80"] }],
});
check(modifierXarchLookup(mixed, "sm_103a", "MIX", "PRIVATE", ["sm_90a"]).status === "rejected",
      "an unproven row outranks a verified row covering the same claim");

// ---- error class ----------------------------------------------------------
check(witnessErrorClass(rejectedRow.error) === "sm_90a decodes the same bits identically",
      "error class is the first reason clause");
check(witnessErrorClass("") === "no reason recorded", "empty error still names a class");
check(witnessErrorClass(null) === "no reason recorded", "null error still names a class");
check(witnessErrorClass("x".repeat(400)).length === 96, "long reasons are capped");
check(witnessErrorClass("x".repeat(400)).endsWith("…"), "capped reasons are elided");

// ---- renders_as -----------------------------------------------------------
const notes = witnessRendersAs(verifiedRow);
check(notes.length === 1 && notes[0].arch === "sm_80" && notes[0].rendersAs === "RED",
      "renders_as is extracted per claimed-absent arch");
check(witnessRendersAs({}).length === 0, "no absent[] → no notes");
check(witnessRendersAs({ absent: [{ arch: "sm_90a" }] }).length === 0,
      "an absent arch without renders_as contributes no note");

// ---- classification -------------------------------------------------------
// 1. Nothing known yet (no artifact, request in flight) — unchanged pending.
check(classify(null, null).kind === "pending", "no evidence at all → pending");

// 2. Artifact absent, live result verified/rejected — pre-artifact behaviour.
const liveVerified = classify(null, { status: "verified", vk: "V", ic_hex: "ab" });
check(liveVerified.kind === "verified" && liveVerified.source === "live",
      "live verified stays verified with no artifact");
check(liveVerified.link.ic_hex === "ab", "verified rows keep their deep link");
const liveRejected = classify(null, { status: "rejected", error: "a; b", vk: "V", ic_hex: "cd" });
check(liveRejected.kind === "unproven" && liveRejected.source === "live",
      "live rejection classifies as unproven from the live source");
check(liveRejected.status === "rejected" && liveRejected.errorClass === "a",
      "the unproven badge carries status + error class");
check(liveRejected.link.ic_hex === "cd", "a rejection keeps its counterexample link");
check(classify(null, { status: "inconclusive" }).status === "inconclusive",
      "inconclusive is reported as itself, not folded into rejected");
check(classify(null, { }).kind === "unproven",
      "a live result with no status is unproven, never verified");

// 3. Published unproven, no live result — the row warns immediately.
const pubUnproven = classify(rejectedRow, null);
check(pubUnproven.kind === "unproven" && pubUnproven.source === "published",
      "a published rejected claim warns without any live request");
check(pubUnproven.errorClass === "sm_90a decodes the same bits identically",
      "published unproven carries the error class");
check(pubUnproven.rendersAs.length === 0, "an unproven claim asserts no renders_as");
const pubInconclusive = classify(inconclusiveRow, null);
check(pubInconclusive.kind === "unproven" && pubInconclusive.status === "inconclusive",
      "a published inconclusive claim is unproven, not no-data");
check(pubInconclusive.link === null, "no bits ⇒ no link, but still a warning");

// 4. Published verified — links through, and surfaces renders_as.
const pubVerified = classify(verifiedRow, null);
check(pubVerified.kind === "verified" && pubVerified.source === "published",
      "a published verified claim links without a live request");
check(pubVerified.rendersAs.length === 1 &&
      pubVerified.rendersAs[0].rendersAs === "RED" &&
      pubVerified.rendersAs[0].arch === "sm_80",
      "a verified claim surfaces namespace-scoped absence");

// 5. Sources disagree — the failure is still shown, the witness still links.
const disputedLive = classify(rejectedRow, { status: "verified", vk: "V", ic_hex: "ef" });
check(disputedLive.kind === "disputed" && disputedLive.source === "live",
      "live proof over a published failure is disputed, not plain verified");
check(disputedLive.status === "rejected" && disputedLive.errorClass.startsWith("sm_90a"),
      "the disputed verdict keeps the failing side's status and reason");
check(disputedLive.link.ic_hex === "ef", "the disputed verdict links the real witness");
const disputedPub = classify(verifiedRow, { status: "inconclusive", error: "oracle unavailable" });
check(disputedPub.kind === "disputed" && disputedPub.source === "published",
      "a live failure against published proof is disputed too");
check(disputedPub.rendersAs.length === 1,
      "the disputed verdict still carries the proof's renders_as note");

// 6. Regression guard: no verdict may ever be silently dropped.
for (const [pub, live] of [[rejectedRow, null], [inconclusiveRow, null],
                           [null, { status: "rejected" }], [rejectedRow, { status: "verified" }],
                           [verifiedRow, { status: "rejected" }]]) {
  const v = classify(pub, live);
  check(v.kind === "unproven" || v.kind === "disputed",
        "every claim with a failing side renders a warning kind, got " + v.kind);
  check(typeof v.errorClass === "string" && v.errorClass.length > 0,
        "every warning kind names an error class");
}

console.log(`js_modifier_xarch_evidence_logic: ${checks} checks passed`);
