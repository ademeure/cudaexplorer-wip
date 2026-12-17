#!/usr/bin/env node
// Bundle gate for modifier constant/dynamic projection.
//
// This extracts and executes the REAL generic viewer implementation, then
// checks every modifier group in every supplied schema. It intentionally has
// no mnemonic or token allow-list.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import vm from "node:vm";

function extractFn(source, name) {
  const re = new RegExp("\\n(?:async\\s+)?function " + name + "\\s*\\(", "g");
  const m = re.exec("\n" + source);
  if (!m) throw new Error(`function not found in app.js: ${name}`);
  const body = ("\n" + source).slice(m.index);
  const open = body.indexOf("{");
  let depth = 0;
  for (let i = open; i < body.length; i++) {
    if (body[i] === "{") depth++;
    else if (body[i] === "}" && --depth === 0) return body.slice(1, i + 1);
  }
  throw new Error(`unbalanced function in app.js: ${name}`);
}

function extractConst(source, name) {
  const m = new RegExp("\\nconst " + name + "\\s*=\\s*([^;]+);").exec("\n" + source);
  if (!m) throw new Error(`constant not found in app.js: ${name}`);
  return `const ${name} = ${m[1]};`;
}

let appPath = null;
const schemaPaths = [];
for (let i = 2; i < process.argv.length; i++) {
  if (process.argv[i] === "--app") appPath = process.argv[++i];
  else schemaPaths.push(process.argv[i]);
}
if (!appPath || !schemaPaths.length) {
  console.error("usage: audit_modifier_semantics.mjs --app APP.JS SCHEMA.json ...");
  process.exit(2);
}

// app.js and its modules (app/*.js).
const appDir = join(dirname(appPath), "app");
const app = [appPath, ...(existsSync(appDir) ? readdirSync(appDir).filter(f => f.endsWith(".js")).sort().map(f => join(appDir, f)) : [])]
  .map(f => readFileSync(f, "utf8")).join("\n");
const schemas = schemaPaths.map(path => ({ path, schema: JSON.parse(readFileSync(path, "utf8")) }));
const names = [
  "isPlaceholderToken", "groupWindows", "formatBitRuns", "formatBitWindows",
  "groupBitsLabel", "modifierGroupDomainComplete", "factorCompleteModifierGroup",
  "factorSynthHeadGroup", "variantSemanticConstants", "effectiveConstantGroupTokens",
];
const sandbox = { schemas, Map, Set, Number, Array, String, Object, JSON };
vm.createContext(sandbox);
vm.runInContext(`
${extractConst(app, "PLACEHOLDER_TOKEN_RE")}
${names.map(name => extractFn(app, name)).join("\n")}

const errors = [];
const report = { schemas: schemas.length, variants: 0, groups: 0,
  complete_groups: 0, factorable_groups: 0, factored_constant_tokens: 0,
  sparse_groups: 0 };
const multiset = parts => {
  const out = new Map();
  for (const part of parts) out.set(part, (out.get(part) || 0) + 1);
  return JSON.stringify([...out].sort((a, b) => a[0].localeCompare(b[0])));
};
for (const { path, schema } of schemas) {
  for (const [vk, variant] of Object.entries(schema.variants || {})) {
    report.variants++;
    const expected = [], expectedSeen = new Set();
    for (const token of variant.constant_modifiers || []) {
      const t = String(token);
      if (t && !expectedSeen.has(t)) { expectedSeen.add(t); expected.push(t); }
    }
    for (const [gi, group] of (variant.modifier_groups || []).entries()) {
      report.groups++;
      const complete = modifierGroupDomainComplete(group);
      if (complete) report.complete_groups++; else report.sparse_groups++;
      const factored = factorCompleteModifierGroup(group);
      if (!complete && factored)
        errors.push(\`\${path}:\${vk}:g\${gi}: sparse group was factored\`);
      if (!factored) continue;
      report.factorable_groups++;
      report.factored_constant_tokens += factored.constants.length;
      for (const token of factored.constants) {
        if (isPlaceholderToken(token))
          errors.push(\`\${path}:\${vk}:g\${gi}: placeholder classified constant: \${token}\`);
        if (!expectedSeen.has(token)) { expectedSeen.add(token); expected.push(token); }
      }
      for (const entry of factored.entries) {
        let at = 0;
        for (const token of factored.constants) {
          while (at < entry.parts.length && entry.parts[at] !== token) at++;
          if (at >= entry.parts.length) {
            errors.push(\`\${path}:\${vk}:g\${gi}: constant order not present in value \${entry.value}\`);
            break;
          }
          at++;
        }
        const residual = String(factored.residual[entry.value] || '').split('.').filter(Boolean);
        if (multiset(entry.parts) !== multiset([...factored.constants, ...residual]))
          errors.push(\`\${path}:\${vk}:g\${gi}: token conservation failed for value \${entry.value}\`);
      }
      if (group.role === 'synth_head') {
        const narrow = factorSynthHeadGroup(group);
        if (!narrow || JSON.stringify(narrow.constants) !== JSON.stringify(factored.constants))
          errors.push(\`\${path}:\${vk}:g\${gi}: synth wrapper diverged from generic factorizer\`);
      }
    }
    const actual = variantSemanticConstants(variant).map(entry => entry.token);
    if (JSON.stringify(actual) !== JSON.stringify(expected))
      errors.push(\`\${path}:\${vk}: semantic projection mismatch expected=\${expected} actual=\${actual}\`);
  }
}
globalThis.auditResult = { ok: errors.length === 0, ...report,
  errors: errors.slice(0, 100), error_count: errors.length };
`, sandbox);

console.log(JSON.stringify(sandbox.auditResult));
if (!sandbox.auditResult.ok) process.exitCode = 1;
