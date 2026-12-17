// A schema as the server packs it for the wire (sass-isa/schema-pack@1, viewer/server/schema_pack.py):
// each value table once, as runs. unpackSchema gives back the document the server packed, and a
// document that is not packed (an older server, the offline export) comes back as it is.

function expandTable(t) {
  const out = {};
  const { s, k, n, i } = t;
  let key = 0;
  for (let j = 0; j < n.length; j++) {
    key += k[j];
    const value = s[i[j]];
    for (const end = key + n[j]; key < end; key++) out[key] = value;
  }
  return out;
}

// The tables are nine tenths of a schema and a page shows a few of them, so a table is expanded when it
// is first read, about 30 ms for the largest. The property lists, reads, assigns and deletes like the
// plain one, and each reference gets a table of its own, as JSON.parse of the plain file would give it.
function lazyTable(parent, key, t) {
  let table, ready = false;
  Object.defineProperty(parent, key, {
    enumerable: true, configurable: true,
    get() { if (!ready) { table = expandTable(t); ready = true; } return table; },
    set(value) { table = value; ready = true; },
  });
}

function unpackSchema(doc) {
  if (!doc || doc.$pack !== 1) return doc;
  const tables = doc.$tables;
  delete doc.$tables;
  delete doc.$pack;
  const isRef = node => !Array.isArray(node) && Object.hasOwn(node, '$t');
  const walk = node => {
    for (const key of Object.keys(node)) {
      const child = node[key];
      if (!child || typeof child !== 'object') continue;
      if (!isRef(child)) walk(child);
      else if (Array.isArray(node)) node[key] = expandTable(tables[child.$t]);
      else lazyTable(node, key, tables[child.$t]);
    }
  };
  walk(doc);
  return doc;
}

export { unpackSchema };
