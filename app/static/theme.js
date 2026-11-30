// Light by default. Dark only when the visitor picks it, remembered on this device.
// Loaded in <head> (not deferred) so a saved dark choice applies before the page
// paints, with no white flash.
(function () {
  var root = document.documentElement;
  var KEY = "ioot-theme";
  try {
    if (localStorage.getItem(KEY) === "dark") root.dataset.theme = "dark";
  } catch (e) { /* storage blocked: stay light */ }

  function isDark() { return root.dataset.theme === "dark"; }

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("[data-theme-toggle]").forEach(function (btn) {
      function label() {
        btn.setAttribute("aria-label", isDark() ? "Switch to light theme" : "Switch to dark theme");
        btn.setAttribute("aria-pressed", String(isDark()));
      }
      label();
      btn.addEventListener("click", function () {
        if (isDark()) delete root.dataset.theme;
        else root.dataset.theme = "dark";
        try { localStorage.setItem(KEY, isDark() ? "dark" : "light"); } catch (e) {}
        label();
      });
    });
  });
})();
