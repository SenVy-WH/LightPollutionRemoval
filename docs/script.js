(() => {
  "use strict";

  // 1. Curated real-world before/after scenes for the Hero interactive slider
  const HERO_SCENES = [
    {
      id: "95",
      title: "Bayfront Spire",
      caption:
        "<strong>Bayfront Spire:</strong> Suppresses wide-area warm sky glow and facade bloom while retaining crisp golden spire latticework and calm water reflections.",
    },
    {
      id: "88",
      title: "Waterfront Pavilion",
      caption:
        "<strong>Waterfront Pavilion:</strong> Clears pervasive purple-magenta atmospheric haze and bright rooftop bloom while keeping architectural ribs and water colors intact.",
    },
    {
      id: "65",
      title: "Silhouetted Harbor",
      caption:
        "<strong>Silhouetted Harbor:</strong> Removes heavy orange-amber sky glow and tower glare while preserving warm golden city lights, silhouettes, and vivid crimson reflections.",
    },
    {
      id: "45",
      title: "Twin Towers",
      caption:
        "<strong>Twin Towers:</strong> Clears mixed warm-yellow smog on the left and cool-cyan haze on the right without distorting skyline lighting or facade geometry.",
    },
    {
      id: "22",
      title: "Coastal Towers",
      caption:
        "<strong>Coastal Towers:</strong> Eliminates cyan atmospheric scattering and sail-building halo bloom without darkening skyscraper lights or shoreline reflections.",
    },
    {
      id: "58",
      title: "Urban Street Glare",
      caption:
        "<strong>Urban Street Glare:</strong> Removes scattered headlight reflection glare on the bus rear and tightens red traffic-signal halos without erasing genuine lamps.",
    },
  ];

  // 2. Curated baseline comparison scenes (8 real-world + 2 synthetic with ground truth)
  const CMP_SCENES = [
    {
      id: "65",
      label: "Silhouetted Harbor",
      note: "Warm harbor haze and intense tower bloom: Multinex\u2020 shifts warm golden buildings toward unnatural green-cyan while leaving residual spots; our method clears the sky glow and preserves rich nocturnal colors.",
    },
    {
      id: "45",
      label: "Twin Towers",
      note: "Mixed warm smog and cool atmospheric haze: Multinex\u2020 leaves dense amber haze around the left tower and darkens the right sky toward blue; our method removes both scattering bands cleanly.",
    },
    {
      id: "88",
      label: "Waterfront Pavilion",
      note: "Pervasive purple-violet sky glow and rooftop bloom: Multinex\u2020 tints the sky navy while leaving magenta rooftop halos, SFSNiD\u2020 retains mottled haze, and GuidedAPSF turns the sky muddy brown.",
    },
    {
      id: "41",
      label: "Ferry Waterfront",
      note: "Broad horizon haze and bright violet-blue building bloom: Multinex\u2020 retains cool neon halos and drains warm reflections toward gray, whereas our method contracts halos while preserving water warmth.",
    },
    {
      id: "81",
      label: "Aerial Metropolis",
      note: "Heavy blue atmospheric scattering across dense high-rises: Multinex\u2020 shifts the city toward purple-magenta with lingering glow, whereas our method restores clean metropolitan illumination.",
    },
    {
      id: "98",
      label: "Harbor Light Trails",
      note: "Washed-out urban haze above long-exposure boat trails: Multinex\u2020 turns the night sky saturated royal blue, while SFSNiD\u2020 and deflare models retain diffuse purple glare across the skyline.",
    },
    {
      id: "22",
      label: "Coastal Towers",
      note: "Wide-area cyan sky glow and sail-building halo: Multinex\u2020 retains bright neon halos around waterfront towers and GuidedAPSF creates dark sky arcs, while our method clears both sky glow and local bloom.",
    },
    {
      id: "58",
      label: "Urban Street Glare",
      note: "Intense reflection glare and red signal bloom: SFSNiD\u2020 turns the glare into a blue blotch, GuidedAPSF over-darkens surrounding structures, and deflare models leave vehicle glare intact.",
    },
    {
      id: "syn1",
      label: "Moonlit Skyline (Syn)",
      hasGt: true,
      note: "Synthetic test scene with ground truth: Multinex\u2020 erases the moon, leaves brown-pink rooftop bloom, and introduces a greenish building cast, while our restoration closely matches the clean reference.",
    },
    {
      id: "syn2",
      label: "Skyline Beams (Syn)",
      hasGt: true,
      note: "Synthetic test scene with ground truth: Multinex\u2020 retains bright vertical light cones and sky color blotches, whereas our method removes directional beams and broad sky glow cleanly.",
    },
  ];

  const CMP_METHODS = [
    { slug: "input", label: "Input" },
    { slug: "multinex_ft", label: "Multinex\u2020 (CVPR'26)" },
    { slug: "sfsnid_ft", label: "SFSNiD\u2020 (CVPR'24)" },
    { slug: "flare7kpp", label: "Flare7K++ (TPAMI'24)" },
    { slug: "guidedapsf", label: "GuidedAPSF (ACM MM'23)" },
    { slug: "wgsfnet", label: "WGSFNet (AAAI'26)" },
    { slug: "liuwu", label: "Liu & Wu (arXiv'21)" },
    { slug: "gt", label: "Ground Truth", synOnly: true },
  ];

  // 3. Subjective User Study data (Table III: 100 participants, 12,000 entries)
  const USER_STUDY = [
    { name: "Ours", top1: 66.8, rank: 1.46, ours: true },
    { name: "Multinex\u2020 (CVPR'26)", top1: 11.6, rank: 3.97 },
    { name: "SFSNiD\u2020 (CVPR'24)", top1: 4.5, rank: 4.64 },
    { name: "Flare7K++ (TPAMI'24)", top1: 0.4, rank: 5.49 },
    { name: "WGSFNet (AAAI'26)", top1: 1.8, rank: 5.72 },
    { name: "NightEnhancement\u2020 (ECCV'22)", top1: 2.8, rank: 6.06 },
    { name: "GuidedAPSF (ACM MM'23)", top1: 2.7, rank: 6.55 },
    { name: "IntrinsicHDR (ECCV'24)", top1: 0.3, rank: 7.2 },
    { name: "NightHaze (AAAI'25)", top1: 8.1, rank: 8.02 },
    { name: "Liu & Wu (arXiv'21)", top1: 1.0, rank: 8.52 },
    { name: "RecurrentHDR (SIGGRAPH Asia'26)", top1: 0.0, rank: 8.66 },
    { name: "BiLaLoRA\u2020 (CVPR'26)", top1: 0.0, rank: 11.72 },
  ];

  // Reusable split-slider controller
  function bindCompareSlider(stageId, beforeWrapId, dividerId, rangeId) {
    const stage = document.getElementById(stageId);
    const beforeWrap = document.getElementById(beforeWrapId);
    const divider = document.getElementById(dividerId);
    const range = document.getElementById(rangeId);

    const setPos = (pct) => {
      const clamped = Math.max(0, Math.min(100, Number(pct)));
      beforeWrap.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
      divider.style.left = `${clamped}%`;
      range.value = String(clamped);
      stage.dataset.position = String(clamped);
    };

    range.addEventListener("input", (e) => setPos(e.target.value));

    let dragging = false;
    const updateFromClientX = (clientX) => {
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setPos(pct);
    };

    stage.addEventListener("pointerdown", (e) => {
      dragging = true;
      stage.setPointerCapture?.(e.pointerId);
      updateFromClientX(e.clientX);
    });
    stage.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      updateFromClientX(e.clientX);
    });
    stage.addEventListener("pointerup", () => {
      dragging = false;
    });
    stage.addEventListener("pointercancel", () => {
      dragging = false;
    });

    setPos(50);
    return { setPos };
  }

  // Hero slider + filmstrip thumbnails
  const heroSlider = bindCompareSlider(
    "hero-compare",
    "hero-before-wrap",
    "hero-divider",
    "hero-range"
  );
  const heroBeforeImg = document.getElementById("hero-before-img");
  const heroAfterImg = document.getElementById("hero-after-img");
  const heroCaption = document.getElementById("hero-caption");
  const heroThumbs = document.getElementById("hero-thumbs");

  function selectHeroScene(index) {
    const scene = HERO_SCENES[index];
    heroBeforeImg.src = `assets/scenes/${scene.id}_input.jpg`;
    heroAfterImg.src = `assets/scenes/${scene.id}_ours.jpg`;
    heroCaption.innerHTML = scene.caption;
    heroThumbs.querySelectorAll(".thumb-btn").forEach((btn, idx) => {
      btn.classList.toggle("is-active", idx === index);
      btn.setAttribute("aria-selected", idx === index ? "true" : "false");
    });
    heroSlider.setPos(50);
  }

  HERO_SCENES.forEach((scene, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `thumb-btn${idx === 0 ? " is-active" : ""}`;
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", idx === 0 ? "true" : "false");
    btn.innerHTML = `<img src="assets/scenes/${scene.id}_ours.jpg" alt="${scene.title}" loading="lazy" /><span>${scene.title}</span>`;
    btn.addEventListener("click", () => selectHeroScene(idx));
    heroThumbs.appendChild(btn);
  });

  // Baseline comparison viewer
  const baselineSlider = bindCompareSlider(
    "baseline-compare",
    "cmp-before-wrap",
    "cmp-divider",
    "cmp-range"
  );
  const cmpSceneTabs = document.getElementById("cmp-scene-tabs");
  const cmpMethodTabs = document.getElementById("cmp-method-tabs");
  const cmpBeforeImg = document.getElementById("cmp-before-img");
  const cmpAfterImg = document.getElementById("cmp-after-img");
  const cmpLeftLabel = document.getElementById("cmp-left-label");
  const cmpNote = document.getElementById("cmp-note");
  const sideInputImg = document.getElementById("side-input-img");
  const sideBaselineImg = document.getElementById("side-baseline-img");
  const sideBaselineLabel = document.getElementById("side-baseline-label");
  const sideOursImg = document.getElementById("side-ours-img");
  const cmpSplitPanel = document.getElementById("cmp-split-panel");
  const cmpSidePanel = document.getElementById("cmp-side-panel");

  let activeCmpScene = 0;
  let activeCmpMethod = 1; // Default to Multinex† (strongest baseline)

  function renderBaselineComparison() {
    const scene = CMP_SCENES[activeCmpScene];
    if (CMP_METHODS[activeCmpMethod].synOnly && !scene.hasGt) {
      activeCmpMethod = 1;
    }
    const method = CMP_METHODS[activeCmpMethod];
    let leftSrc;
    if (method.slug === "input") {
      leftSrc = `assets/scenes/${scene.id}_input.jpg`;
    } else if (method.slug === "gt") {
      leftSrc = `assets/scenes/${scene.id}_gt.jpg`;
    } else {
      leftSrc = `assets/baselines/${scene.id}_${method.slug}.jpg`;
    }
    const oursSrc = `assets/scenes/${scene.id}_ours.jpg`;

    cmpBeforeImg.src = leftSrc;
    cmpAfterImg.src = oursSrc;
    cmpLeftLabel.textContent = method.label;
    cmpNote.textContent = scene.note;

    sideInputImg.src = `assets/scenes/${scene.id}_input.jpg`;
    sideBaselineImg.src = leftSrc;
    sideBaselineLabel.textContent = method.label;
    sideOursImg.src = oursSrc;

    cmpSceneTabs.querySelectorAll(".pill-btn").forEach((b, i) => {
      b.classList.toggle("is-active", i === activeCmpScene);
    });
    cmpMethodTabs.querySelectorAll(".pill-btn").forEach((b, i) => {
      const m = CMP_METHODS[i];
      b.classList.toggle("is-hidden", Boolean(m.synOnly && !scene.hasGt));
      b.classList.toggle("is-active", i === activeCmpMethod);
    });
  }

  CMP_SCENES.forEach((scene, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill-btn";
    btn.textContent = scene.label;
    btn.addEventListener("click", () => {
      activeCmpScene = idx;
      renderBaselineComparison();
      baselineSlider.setPos(50);
    });
    cmpSceneTabs.appendChild(btn);
  });

  CMP_METHODS.forEach((method, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill-btn";
    btn.textContent = method.label;
    btn.addEventListener("click", () => {
      activeCmpMethod = idx;
      renderBaselineComparison();
    });
    cmpMethodTabs.appendChild(btn);
  });

  document.querySelectorAll(".view-mode-switch .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.mode;
      document
        .querySelectorAll(".view-mode-switch .pill-btn")
        .forEach((b) => b.classList.toggle("is-active", b === btn));
      cmpSplitPanel.classList.toggle("is-hidden", mode !== "split");
      cmpSidePanel.classList.toggle("is-hidden", mode !== "side");
    });
  });

  renderBaselineComparison();

  // Method tabs
  document.querySelectorAll(".method-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".method-tabs .tab-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".method-panel").forEach((panel) => {
        panel.classList.toggle("is-active", panel.dataset.panel === target);
      });
    });
  });

  // Results table tabs
  document.querySelectorAll(".table-tabs .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.table;
      document
        .querySelectorAll(".table-tabs .pill-btn")
        .forEach((b) => b.classList.toggle("is-active", b === btn));
      document.querySelectorAll(".table-panel").forEach((panel) => {
        panel.classList.toggle("is-active", panel.dataset.tablePanel === target);
      });
    });
  });

  // Render User Study bars
  const userStudyContainer = document.getElementById("userstudy-bars");
  USER_STUDY.forEach((item) => {
    const row = document.createElement("div");
    row.className = `us-row${item.ours ? " is-ours" : ""}`;
    const widthPct = Math.max(item.top1 > 0 ? 1.5 : 0, (item.top1 / 70) * 100);
    row.innerHTML = `
      <span class="us-name" title="${item.name}">${item.name}</span>
      <div class="us-track" aria-hidden="true">
        <div class="us-fill" style="width: ${widthPct.toFixed(1)}%"></div>
      </div>
      <span class="us-stats">${item.top1.toFixed(2)}% &middot; #${item.rank.toFixed(2)}</span>
    `;
    userStudyContainer.appendChild(row);
  });

  // Copy buttons
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetEl = document.getElementById(btn.dataset.copyTarget);
      if (!targetEl) return;
      const original = btn.textContent;
      try {
        await navigator.clipboard.writeText(targetEl.textContent.trim());
        btn.textContent = "Copied";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(targetEl);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        document.execCommand("copy");
        sel.removeAllRanges();
        btn.textContent = "Copied";
      }
      setTimeout(() => {
        btn.textContent = original;
      }, 1600);
    });
  });
})();
