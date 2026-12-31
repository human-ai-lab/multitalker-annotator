// The tags of a pilot transcript: (F …) filler, (B …) backchannel, (LAUGH), (NOISE), (?). `corpus validate` takes them side by
// side but not one inside another, and no other half-width parenthesis. Each function takes a text and the selection in it and
// returns { text, a, b }: the new text and the new selection. No page needed: tests/test_tags.py runs this with node.
const BARE = "\\((?:LAUGH|NOISE|\\?)\\)";
const tagsIn = (text) => [...text.matchAll(new RegExp(`\\((F|B)\\s+([^()]*)\\)|${BARE}`, "g"))]
  .map((m) => ({ at: m.index, end: m.index + m[0].length, kind: m[1], inner: m[2] }));
const touched = (text, a, b) => tagsIn(text).filter((g) => a < g.end && b > g.at);

// (F …) or (B …) around the selection, or an empty one to type in. A tag that the selection touches is taken apart first, a bare
// tag in it stays outside, and doing the same twice takes the tag off again.
export function wrapTag(text, a, b, kind) {
  const hit = touched(text, a, b);
  if (hit.length) { a = Math.min(a, hit[0].at); b = Math.max(b, hit.at(-1).end); }
  const before = text.slice(0, a), after = text.slice(b);
  if (hit.length === 1 && hit[0].kind === kind && a === hit[0].at && b === hit[0].end) {
    return { text: before + hit[0].inner + after, a, b: a + hit[0].inner.length };
  }
  let some = false, mid = "";
  const plain = text.slice(a, b).replace(/\((?:F|B)\s+([^()]*)\)/g, "$1");
  for (const part of plain.split(new RegExp(`(${BARE})`))) {
    if (new RegExp(`^${BARE}$`).test(part)) { mid += part; continue; }
    const [, lead, inner, trail] = /^(\s*)(.*?)(\s*)$/s.exec(part.replace(/[()]/g, ""));
    mid += inner ? `${lead}(${kind} ${inner})${trail}` : lead + trail;
    some ||= !!inner;
  }
  if (!some) mid += `(${kind} )`;
  const end = before.length + mid.length - (some ? 0 : 1);   // an empty tag: the cursor goes inside it, ready to type
  return { text: before + mid + after, a: end, b: end };
}

// (LAUGH), (NOISE) or (?) in place of the selection; behind a tag rather than inside it.
export function bareTag(text, a, b, id) {
  const cut = touched(text, a, b).filter((g) => (a > g.at && a < g.end) || (b > g.at && b < g.end));
  if (cut.length) a = b = cut.at(-1).end;
  const end = a + id.length + 2;
  return { text: `${text.slice(0, a)}(${id})${text.slice(b)}`, a: end, b: end };
}
