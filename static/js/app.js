/* ============================================================================
   Smart College Helpdesk — progressive-enhancement JS
   Everything here is optional: with JS disabled the app still works
   (forms post normally, the Agent Trace panel is a native <details>).
   ========================================================================== */
(function () {
  "use strict";

  const CFG = window.HELPDESK || {};

  /* ------------------------------------------------------------- theming */
  const THEME_KEY = "helpdesk-theme";

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem(THEME_KEY, theme); } catch (e) { /* ignore */ }
    const btn = document.querySelector("[data-theme-toggle]");
    if (btn) {
      btn.setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
    }
    refreshIcons();
  }

  function initTheme() {
    let stored = null;
    try { stored = localStorage.getItem(THEME_KEY); } catch (e) { /* ignore */ }
    if (!stored) {
      stored = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
    document.documentElement.setAttribute("data-theme", stored);

    document.addEventListener("click", function (event) {
      const toggle = event.target.closest("[data-theme-toggle]");
      if (!toggle) return;
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
      window.dispatchEvent(new CustomEvent("themechange"));
    });
  }

  /* --------------------------------------------------------------- icons */
  function refreshIcons() {
    if (window.lucide && typeof window.lucide.createIcons === "function") {
      window.lucide.createIcons();
    }
  }

  /* ----------------------------------------------------------------- nav */
  function initNav() {
    document.addEventListener("click", function (event) {
      if (event.target.closest("[data-nav-toggle]")) {
        document.body.classList.toggle("nav-open");
        return;
      }
      if (event.target.closest(".scrim")) {
        document.body.classList.remove("nav-open");
        return;
      }
      const link = event.target.closest(".sidebar .nav-item");
      if (link) document.body.classList.remove("nav-open");
    });
  }

  /* --------------------------------------------------------------- toasts */
  const ICONS = { success: "check-circle-2", error: "alert-circle", info: "info" };

  function toast(message, kind) {
    const type = kind || "info";
    const host = document.getElementById("toasts");
    if (!host) return;
    const el = document.createElement("div");
    el.className = "toast " + type;
    el.setAttribute("role", "status");
    el.innerHTML =
      '<i data-lucide="' + (ICONS[type] || ICONS.info) + '"></i>' +
      "<div>" + message + "</div>" +
      '<button class="close" type="button" aria-label="Dismiss"><i data-lucide="x"></i></button>';
    host.appendChild(el);
    refreshIcons();
    const remove = function () { el.remove(); };
    el.querySelector(".close").addEventListener("click", remove);
    setTimeout(remove, type === "error" ? 8000 : 4500);
  }

  function initFlashes() {
    (CFG.flashes || []).forEach(function (item) { toast(item[1], item[0]); });
  }

  /* ------------------------------------------------------- notifications */
  function initNotifications() {
    const bell = document.querySelector("[data-notifications]");
    if (!bell) return;
    const panel = document.getElementById("notification-panel");
    if (!panel) return;

    function render(payload) {
      const count = payload.unread || 0;
      const dot = bell.querySelector(".dot");
      if (dot) dot.hidden = count === 0;
      bell.setAttribute("aria-label", count + " unread notifications");
      if (!payload.items.length) {
        panel.innerHTML = '<div class="empty" style="padding:var(--sp-5)"><p>No notifications yet.</p></div>';
        return;
      }
      panel.innerHTML = payload.items.map(function (item) {
        const href = item.complaint_id ? CFG.urlComplaint.replace("0", item.complaint_id) : "#";
        return '<a class="notif' + (item.is_read ? "" : " is-unread") + '" href="' + href + '">' +
          escapeHtml(item.message) +
          '<span class="when">' + escapeHtml(item.created_at) + "</span></a>";
      }).join("");
    }

    let loaded = false;
    bell.addEventListener("click", function (event) {
      event.stopPropagation();
      const isOpen = !panel.hidden;
      panel.hidden = isOpen;
      if (isOpen) return;
      fetch(CFG.urlNotifications, { headers: { Accept: "application/json" } })
        .then(function (r) { return r.json(); })
        .then(function (payload) { render(payload); loaded = true; })
        .catch(function () { panel.innerHTML = '<div class="notif">Could not load notifications.</div>'; });
    });

    document.addEventListener("click", function (event) {
      if (!panel.hidden && !event.target.closest("[data-notifications]") && !event.target.closest("#notification-panel")) {
        panel.hidden = true;
      }
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && !panel.hidden) { panel.hidden = true; bell.focus(); }
    });

    // Mark everything read the first time the panel is opened.
    bell.addEventListener("click", function () {
      if (loaded && !bell.dataset.read) {
        bell.dataset.read = "1";
        fetch(CFG.urlNotificationsRead, {
          method: "POST",
          headers: { "X-CSRFToken": CFG.csrfToken || "", Accept: "application/json" }
        }).catch(function () { /* ignore */ });
      }
    });
  }

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  /* --------------------------------------------------------- char counter */
  function initCounters() {
    document.querySelectorAll("[data-counter-for]").forEach(function (row) {
      const area = document.getElementById(row.dataset.counterFor);
      const out = row.querySelector("[data-counter-value]");
      if (!area || !out) return;
      const max = parseInt(area.getAttribute("maxlength") || "0", 10);
      function update() {
        out.textContent = area.value.length + (max ? " / " + max : "");
        out.classList.toggle("over", max > 0 && area.value.length > max);
      }
      area.addEventListener("input", update);
      update();
    });
  }

  /* -------------------------------------------------------------- stars */
  function initStars() {
    document.querySelectorAll("[data-stars]").forEach(function (group) {
      const input = document.getElementById(group.dataset.stars);
      const buttons = Array.prototype.slice.call(group.querySelectorAll(".star"));
      function paint(value) {
        buttons.forEach(function (btn, index) {
          btn.classList.toggle("is-on", index < value);
          btn.setAttribute("aria-checked", String(index + 1 === value));
        });
      }
      const initial = input && input.value ? parseInt(input.value, 10) : 0;
      paint(initial);

      buttons.forEach(function (btn, index) {
        btn.addEventListener("click", function () {
          if (input) input.value = String(index + 1);
          group.dataset.value = String(index + 1);
          paint(index + 1);
        });
        btn.addEventListener("mouseenter", function () { paint(index + 1); });
      });
      group.addEventListener("mouseleave", function () {
        paint(input && input.value ? parseInt(input.value, 10) : 0);
      });
    });
  }

  /* -------------------------------------------------------------- charts */
  function chartColors() {
    const styles = getComputedStyle(document.documentElement);
    return {
      text: styles.getPropertyValue("--text-muted").trim() || "#64748b",
      grid: styles.getPropertyValue("--border").trim() || "#e2e8f0",
      series: ["#4f46e5", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]
    };
  }

  function buildConfig(kind, payload) {
    const c = chartColors();
    const base = {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 400 },
      plugins: {
        legend: {
          display: payload.legend !== false,
          position: payload.legendPosition || "bottom",
          labels: { color: c.text, boxWidth: 12, boxHeight: 12, usePointStyle: true, padding: 14 }
        },
        tooltip: { enabled: true }
      }
    };

    if (kind === "doughnut" || kind === "pie") {
      return Object.assign(base, {
        type: kind,
        data: {
          labels: payload.labels,
          datasets: [{ data: payload.values, backgroundColor: payload.colors || c.series, borderWidth: 0, hoverOffset: 4 }]
        },
        options: Object.assign(base, { cutout: kind === "doughnut" ? "62%" : 0 })
      });
    }

    const scales = {
      x: { grid: { display: false }, ticks: { color: c.text, maxRotation: 0, autoSkipPadding: 12 } },
      y: { beginAtZero: true, grid: { color: c.grid, drawBorder: false }, ticks: { color: c.text, precision: 0 } }
    };

    return Object.assign(base, {
      type: kind === "line" ? "line" : "bar",
      data: {
        labels: payload.labels,
        datasets: (payload.series || []).map(function (s, i) {
          return {
            label: s.label,
            data: s.data,
            backgroundColor: kind === "line" ? "transparent" : (s.color || c.series[i % c.series.length]),
            borderColor: s.color || c.series[i % c.series.length],
            borderWidth: 2,
            tension: 0.35,
            pointRadius: 2,
            pointHoverRadius: 4,
            fill: false,
            borderRadius: kind === "bar" ? 6 : 0,
            maxBarThickness: 38
          };
        })
      },
      options: Object.assign(base, { scales: scales })
    });
  }

  let activeCharts = [];

  function initCharts() {
    if (!window.Chart) return;
    activeCharts.forEach(function (chart) { chart.destroy(); });
    activeCharts = [];

    document.querySelectorAll("canvas[data-chart]").forEach(function (canvas) {
      const holder = document.getElementById(canvas.id + "-data");
      if (!holder) return;
      let payload;
      try { payload = JSON.parse(holder.textContent); } catch (e) { return; }
      try {
        activeCharts.push(new window.Chart(canvas, buildConfig(canvas.dataset.chart, payload)));
      } catch (e) { /* ignore a malformed chart */ }
    });
  }

  /* ---------------------------------------------------- analysis polling */
  function initAnalysisPolling() {
    const box = document.querySelector("[data-analyzing-for]");
    if (!box) return;
    const url = box.dataset.analyzingFor;
    let attempts = 0;

    const timer = setInterval(function () {
      attempts += 1;
      fetch(url, { headers: { Accept: "application/json" } })
        .then(function (r) { return r.json(); })
        .then(function (payload) {
          if (payload.done) {
            clearInterval(timer);
            toast("Analysis complete — refreshing…", "success");
            setTimeout(function () { window.location.reload(); }, 600);
          }
        })
        .catch(function () { /* keep polling */ });

      if (attempts > 40) {  // ~80s safety stop
        clearInterval(timer);
        box.querySelector(".analyzing-head span").textContent = "Still working — refresh the page in a moment.";
      }
    }, 2000);
  }

  /* ------------------------------------------------------------ copy text */
  function initCopy() {
    document.addEventListener("click", function (event) {
      const btn = event.target.closest("[data-copy]");
      if (!btn) return;
      const target = document.getElementById(btn.dataset.copy);
      if (!target) return;
      const text = target.value !== undefined ? target.value : target.textContent;
      navigator.clipboard.writeText(text).then(
        function () { toast("Copied to clipboard.", "success"); },
        function () { toast("Copy failed — select the text manually.", "error"); }
      );
    });
  }

  /* --------------------------------------------------------------- legacy */
  /* Plain <form method="post"> needs a CSRF token; Jinja injects one as a
     hidden field. For any form that forgot it, inject from the meta tag. */
  function initCsrf() {
    const token = CFG.csrfToken;
    if (!token) return;
    document.querySelectorAll("form[method='post'], form[method='POST']").forEach(function (form) {
      if (form.querySelector("input[name='csrf_token']")) return;
      const field = document.createElement("input");
      field.type = "hidden";
      field.name = "csrf_token";
      field.value = token;
      form.appendChild(field);
    });
  }

  /* ---------------------------------------------------------- role select */
  /* The department picker only matters for staff/admin accounts. */
  function initRoleSelect() {
    document.querySelectorAll("[data-role-select]").forEach(function (select) {
      const form = select.closest("form");
      const field = (form && form.querySelector("[data-department-field]")) ||
        document.querySelector("[data-department-field]");
      if (!field) return;
      function sync() { field.hidden = select.value === "student"; }
      select.addEventListener("change", sync);
      sync();
    });
  }

  /* -------------------------------------------------------------- startup */
  function boot() {
    initTheme();
    initNav();
    initFlashes();
    initNotifications();
    initCounters();
    initStars();
    initCharts();
    initAnalysisPolling();
    initCopy();
    initCsrf();
    initRoleSelect();
    refreshIcons();
    window.addEventListener("themechange", initCharts);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }

  window.HelpdeskUI = { toast: toast, refreshIcons: refreshIcons, charts: initCharts };
})();
