// Sign-in page of the shared server (tools/login.py). Plain script, no build step.
const $ = (id) => document.getElementById(id);
const q = new URLSearchParams(location.search);
const token = q.get("token");
// only a path on this site: never a full URL, never "//host"
const next = (() => { const n = q.get("next") || "/annotate"; return n.startsWith("/") && !n.startsWith("//") && !n.includes("\\") ? n : "/annotate"; })();

function say(text, bad) {
  const m = $("msg");
  m.textContent = text;
  m.hidden = !text;
  m.className = "banner" + (bad ? "" : " info");
}
function show(form) {
  for (const f of ["fLogin", "fForgot", "fNew"]) $(f).hidden = f !== form;
  say("");
}
async function post(url, body) {
  try {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    return { ok: r.ok, status: r.status, j: (await r.json().catch(() => null)) || {} };
  } catch {
    return { ok: false, status: 0, j: { detail: "The server cannot be reached. Try again in a moment." } };
  }
}
const why = (r) => (typeof r.j.detail === "string" ? r.j.detail : "Something went wrong.");

$("fLogin").onsubmit = async (e) => {
  e.preventDefault();
  const r = await post("/auth/login", { email: $("email").value, password: $("password").value });
  if (!r.ok) return say(why(r), true);
  if (r.j.must_change) { $("current").value = $("password").value; return changeForm("Choose your own password", false); }
  location.href = next;
};

function changeForm(title, asksCurrent) {
  show("fNew");
  $("newTitle").textContent = title;
  $("current").hidden = !asksCurrent;
  $("current").required = asksCurrent;
  $("fNew").dataset.mode = "change";
}

$("fNew").onsubmit = async (e) => {
  e.preventDefault();
  if ($("new1").value !== $("new2").value) return say("The two passwords differ.", true);
  const r = token
    ? await post("/auth/reset", { token, new: $("new1").value })
    : await post("/auth/password", { current: $("current").value, new: $("new1").value });
  if (!r.ok) return say(why(r), true);
  if (token) { history.replaceState(null, "", "/auth/login"); show("fLogin"); return say("Password changed. Sign in with it."); }
  location.href = next;
};

$("forgotLink").onclick = (e) => { e.preventDefault(); show("fForgot"); };
document.querySelectorAll("[data-back]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); show("fLogin"); }));
$("fForgot").onsubmit = async (e) => {
  e.preventDefault();
  const r = await post("/auth/forgot", { email: $("forgotEmail").value });
  say(r.ok ? r.j.detail : why(r), !r.ok);
};

(async () => {
  const get = (url) => fetch(url).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const cfg = (await get("/auth/config")) || {};
  $("forgotLink").hidden = !cfg.reset;
  $("noReset").hidden = !!cfg.reset;
  if (token) { changeForm("Choose a new password", false); return; }
  if ((await get("/auth/me"))?.must_change) changeForm("Choose your own password", true);   // signed in with a temporary password: finish changing it
})();
