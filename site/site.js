(function () {
  var THEME_KEY = 'steric-docs-theme';

  function applyTheme(mode) {
    document.documentElement.setAttribute('data-theme', mode);
    var btn = document.getElementById('theme-toggle-btn');
    if (btn) {
      btn.setAttribute('aria-label', mode === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
      btn.textContent = mode === 'dark' ? 'Light' : 'Dark';
    }
  }

  var saved = null;
  try { saved = localStorage.getItem(THEME_KEY); } catch (_) {}
  var initial = saved || (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
  applyTheme(initial);

  document.addEventListener('DOMContentLoaded', function () {
    applyTheme(document.documentElement.getAttribute('data-theme') || initial);

    var themeBtn = document.getElementById('theme-toggle-btn');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
        applyTheme(next);
        try { localStorage.setItem(THEME_KEY, next); } catch (_) {}
      });
    }

    // Mobile docs sidebar toggle
    var menuBtn = document.getElementById('mobile-menu-btn');
    var sidebar = document.getElementById('docs-sidebar');
    if (menuBtn && sidebar) {
      menuBtn.addEventListener('click', function () {
        sidebar.classList.toggle('open');
      });
    }

    // Landing page interactive hero showcase switcher
    var tabs = document.querySelectorAll('.showcase-tab');
    var heroImg = document.getElementById('showcase-img');
    var heroTitle = document.getElementById('showcase-title');
    var heroMeta = document.getElementById('showcase-meta');
    var heroLink = document.getElementById('showcase-launch');
    if (tabs.length && heroImg) {
      tabs.forEach(function (tab) {
        tab.addEventListener('click', function () {
          tabs.forEach(function (t) { t.classList.remove('active'); });
          tab.classList.add('active');
          heroImg.src = tab.getAttribute('data-src') || '';
          heroImg.alt = tab.getAttribute('data-alt') || '';
          if (heroTitle) heroTitle.textContent = tab.getAttribute('data-title') || '';
          if (heroMeta) heroMeta.textContent = tab.getAttribute('data-meta') || '';
          if (heroLink) heroLink.href = tab.getAttribute('data-href') || './app/';
        });
      });
    }

    // Copy buttons on fenced code blocks and data-copy elements
    document.querySelectorAll('.copy-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var text = btn.getAttribute('data-copy');
        if (!text) {
          var block = btn.closest('.code-block');
          var code = block && block.querySelector('pre code');
          if (!code) return;
          text = code.innerText;
        }
        navigator.clipboard.writeText(text).then(function () {
          var prev = btn.textContent;
          btn.textContent = 'Copied';
          setTimeout(function () { btn.textContent = prev; }, 1400);
        }).catch(function () {});
      });
    });

    // Right-hand TOC scroll-spy
    var tocLinks = Array.prototype.slice.call(document.querySelectorAll('.toc-list a'));
    if (tocLinks.length) {
      var headings = tocLinks
        .map(function (a) {
          var id = (a.getAttribute('href') || '').replace(/^#/, '');
          return { link: a, el: document.getElementById(id) };
        })
        .filter(function (x) { return !!x.el; });

      function updateToc() {
        var y = window.scrollY + 110;
        var active = headings[0];
        for (var i = 0; i < headings.length; i++) {
          if (headings[i].el.offsetTop <= y) active = headings[i];
        }
        tocLinks.forEach(function (a) { a.classList.remove('active'); });
        if (active) active.link.classList.add('active');
      }
      window.addEventListener('scroll', updateToc, { passive: true });
      updateToc();
    }

    // Instant client-side docs search (Cmd/Ctrl+K or Search button)
    var searchBtn = document.getElementById('search-open-btn');
    var backdrop = document.getElementById('search-backdrop');
    var input = document.getElementById('search-input');
    var resultsEl = document.getElementById('search-results');
    var indexCache = null;

    function loadIndex() {
      if (indexCache) return Promise.resolve(indexCache);
      var base = document.documentElement.getAttribute('data-base') || './';
      return fetch(base + 'search-index.json')
        .then(function (r) { return r.json(); })
        .then(function (data) { indexCache = data; return data; })
        .catch(function () { return []; });
    }

    function renderSearch(q) {
      if (!resultsEl) return;
      var query = (q || '').trim().toLowerCase();
      loadIndex().then(function (items) {
        var base = document.documentElement.getAttribute('data-base') || './';
        var matches = items.filter(function (it) {
          if (!query) return true;
          return (it.title + ' ' + it.section + ' ' + it.excerpt).toLowerCase().indexOf(query) !== -1;
        }).slice(0, 14);
        if (!matches.length) {
          resultsEl.innerHTML = '<div class="search-empty">No matching documentation sections.</div>';
          return;
        }
        resultsEl.innerHTML = matches.map(function (it) {
          return '<a class="search-item" href="' + base + it.href + '">'
            + '<strong>' + it.title + '</strong>'
            + '<span>' + it.section + ' — ' + it.excerpt + '</span>'
            + '</a>';
        }).join('');
      });
    }

    function openSearch() {
      if (!backdrop) return;
      backdrop.classList.add('open');
      if (input) {
        input.value = '';
        input.focus();
      }
      renderSearch('');
    }
    function closeSearch() {
      if (backdrop) backdrop.classList.remove('open');
    }

    if (searchBtn) searchBtn.addEventListener('click', openSearch);
    if (backdrop) {
      backdrop.addEventListener('click', function (e) {
        if (e.target === backdrop) closeSearch();
      });
    }
    if (input) {
      input.addEventListener('input', function () { renderSearch(input.value); });
    }
    document.addEventListener('keydown', function (e) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        openSearch();
      } else if (e.key === 'Escape') {
        closeSearch();
      }
    });
  });
})();
