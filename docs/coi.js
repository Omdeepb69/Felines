// Installs sw.js, then reloads once so the page runs cross-origin isolated (multi-core).
// Browsers that cannot do it simply keep the single-core path.
(() => {
  if (self.crossOriginIsolated || !("serviceWorker" in navigator) || !window.isSecureContext) return;
  const KEY = "felines-coi-reloaded";
  navigator.serviceWorker.register("sw.js").then((reg) => {
    if (navigator.serviceWorker.controller) {
      sessionStorage.removeItem(KEY);
      return;
    }
    if (sessionStorage.getItem(KEY)) return;
    const reload = () => {
      sessionStorage.setItem(KEY, "1");
      location.reload();
    };
    if (reg.active) reload();
    else navigator.serviceWorker.addEventListener("controllerchange", reload, { once: true });
  }, () => {});
})();
