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
      id: "45",
      title: "Twin Towers",
      caption:
        "<strong>Twin Towers:</strong> Clears mixed warm-yellow smog on the left and cool-cyan haze on the right without distorting skyline lighting or facade geometry.",
    },
    {
      id: "98",
      title: "Harbor Light Trails",
      caption:
        "<strong>Harbor Light Trails:</strong> Removes washed-out purple-gray skyline haze above the waterfront while preserving sharp skyscrapers and golden boat trails.",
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

  // 2. Curated baseline comparison scenes
  const CMP_SCENES = [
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
      id: "c3",
      label: "Canal Houses",
      note: "Intense riverside glare across illuminated brick facades: Multinex\u2020 leaves washed-out hazy blobs on both sides of the canal, whereas our method recovers sharp architecture and warm reflections.",
    },
    {
      id: "c4",
      label: "Landmark Spire",
      note: "Heavy skyline glow and bright spire bloom: Multinex\u2020 tints the night sky blue with lingering spire and base halos, SFSNiD\u2020 retains hazy clouds, and GuidedAPSF introduces concentric sky rings, while our method clears the glow cleanly.",
    },
    {
      id: "c1",
      label: "Moonlit Skyline",
      note: "Broad skyline glow and intense red-magenta rooftop bloom: Multinex\u2020 erases the moon, leaves brown-pink bloom, and adds a greenish building cast, while our restoration keeps the moon and crisp neon signs intact.",
    },
    {
      id: "c2",
      label: "Skyline Beams",
      note: "Directional light beams and broad horizon glow: Multinex\u2020 retains bright vertical glow cones and sky color blotches, whereas our method removes directional beams and sky glow cleanly.",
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
    const method = CMP_METHODS[activeCmpMethod];
    const leftSrc =
      method.slug === "input"
        ? `assets/scenes/${scene.id}_input.jpg`
        : `assets/baselines/${scene.id}_${method.slug}.jpg`;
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

  document.querySelectorAll(".view-mode-switch .pill-btn[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.mode;
      document
        .querySelectorAll(".view-mode-switch .pill-btn[data-mode]")
        .forEach((b) => b.classList.toggle("is-active", b === btn));
      cmpSplitPanel.classList.toggle("is-hidden", mode !== "split");
      cmpSidePanel.classList.toggle("is-hidden", mode !== "side");
    });
  });

  renderBaselineComparison();

  // General-purpose image editing models comparison
  const EDIT_MODELS = [
    {
      slug: "nano_banana",
      label: "Nano Banana 2",
      note: "Nano Banana 2 preserves the foreground harbor more closely but replaces the polluted urban sky with a hallucinated Milky Way starfield while retaining local rooftop bloom.",
    },
    {
      slug: "gpt_image",
      label: "GPT Image 2.0",
      note: "GPT Image 2.0 alters underlying scene geometry and vessel positions, shifts the night sky toward saturated navy blue, and hallucinates lit facade trusses onto the central tower.",
    },
    {
      slug: "flux_klein",
      label: "FLUX.3 Klein",
      note: "FLUX.3 Klein turns off legitimate building neon signs and boat lights, erases the waterfront Ferris wheel, and hallucinates a band of gray clouds behind the skyline.",
    },
    {
      slug: "qwen_image",
      label: "Qwen-Image-2.1",
      note: "Qwen-Image-2.1 increases global contrast and oversaturates water reflections while leaving purple-blue sky glow and rooftop halos largely intact.",
    },
    {
      slug: "input",
      label: "Input I",
      note: "Original real-world harbor photograph degraded by diffuse horizon sky glow and local rooftop halos, compared directly against our restoration.",
    },
  ];

  const editSlider = bindCompareSlider(
    "edit-compare",
    "edit-before-wrap",
    "edit-divider",
    "edit-range"
  );
  const editModelTabs = document.getElementById("edit-model-tabs");
  const editBeforeImg = document.getElementById("edit-before-img");
  const editLeftLabel = document.getElementById("edit-left-label");
  const editNote = document.getElementById("edit-note");
  const editSplitPanel = document.getElementById("edit-split-panel");
  const editGridPanel = document.getElementById("edit-grid-panel");
  const editControls = document.getElementById("edit-controls");

  let activeEditModel = 0;

  function renderEditComparison() {
    const model = EDIT_MODELS[activeEditModel];
    editBeforeImg.src = `assets/editing/${model.slug}.jpg`;
    editLeftLabel.textContent = model.label;
    editNote.textContent = model.note;
    editModelTabs.querySelectorAll(".pill-btn").forEach((b, i) => {
      b.classList.toggle("is-active", i === activeEditModel);
    });
  }

  EDIT_MODELS.forEach((model, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill-btn";
    btn.textContent = model.label;
    btn.addEventListener("click", () => {
      activeEditModel = idx;
      renderEditComparison();
      editSlider.setPos(50);
    });
    editModelTabs.appendChild(btn);
  });

  document.querySelectorAll("#edit-mode-switch .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.editMode;
      document
        .querySelectorAll("#edit-mode-switch .pill-btn")
        .forEach((b) => b.classList.toggle("is-active", b === btn));
      const isSplit = mode === "split";
      editSplitPanel.classList.toggle("is-hidden", !isSplit);
      editControls.classList.toggle("is-hidden", !isSplit);
      editGridPanel.classList.toggle("is-hidden", isSplit);
    });
  });

  renderEditComparison();

  // Updater mechanism scene switcher (Tab 3)
  const attnInputImg = document.getElementById("attn-input-img");
  const attnWoAttn = document.getElementById("attn-wo-attn");
  const attnWoUpd = document.getElementById("attn-wo-upd");
  const attnWoOut = document.getElementById("attn-wo-out");
  const attnWAttn = document.getElementById("attn-w-attn");
  const attnWUpd = document.getElementById("attn-w-upd");
  const attnWOut = document.getElementById("attn-w-out");

  document.querySelectorAll("#attn-scene-switch .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sid = btn.dataset.attnScene;
      document
        .querySelectorAll("#attn-scene-switch .pill-btn")
        .forEach((b) => b.classList.toggle("is-active", b === btn));
      attnInputImg.src = `assets/method/attn_${sid}_input.jpg`;
      attnWoAttn.src = `assets/method/attn_${sid}_wo_attn.jpg`;
      attnWoUpd.src = `assets/method/attn_${sid}_wo_upd.jpg`;
      attnWoOut.src = `assets/method/attn_${sid}_wo_out.jpg`;
      attnWAttn.src = `assets/method/attn_${sid}_w_attn.jpg`;
      attnWUpd.src = `assets/method/attn_${sid}_w_upd.jpg`;
      attnWOut.src = `assets/method/attn_${sid}_w_out.jpg`;
    });
  });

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
