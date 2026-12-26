(() => {
  "use strict";

  // Keep tab nonce strictly in memory (never in localStorage or sessionStorage).
  const TAB_NONCE = (() => {
    const arr = new Uint8Array(12);
    if (window.crypto && window.crypto.getRandomValues) {
      window.crypto.getRandomValues(arr);
    } else {
      for (let i = 0; i < arr.length; i++) arr[i] = Math.floor(Math.random() * 256);
    }
    return Array.from(arr, (b) => b.toString(16).padStart(2, "0")).join("");
  })();

  const HOLD_LABELS = {
    class_other: "other 클래스 (구 4클래스 보류)",
    unknown_model_schema: "미지원 모델 스키마",
    low_conf: "신뢰도 임계값 미달",
    narrow_overlap_gap: "겹침 클래스 점수 차 부족",
    depth_sparse: "깊이 정보 결손 과다",
    below_min_z: "Min-Z(0.520 m) 미만 근접",
    unfrozen_thresholds_no_5frame_vote: "임계값 미동결 · 5프레임 미적용",
    camera_stale: "카메라 프레임 지연(STALE)",
    no_detection: "검출 없음",
    no_frame: "영상 프레임 없음",
  };

  const ROBOT_STATE_MAP = {
    1: "STANDBY",
    2: "MOVING",
    3: "SAFE_OFF",
    4: "TEACHING",
    5: "SAFE_STOP",
    6: "EMERGENCY_STOP",
  };
  const DRL_STATE_MAP = { 0: "PLAY", 1: "STOP", 2: "HOLD", 3: "LAST" };

  let currentView = "overlay";
  let streamMode = "mjpeg"; // "mjpeg" | "poll"
  let pollTimer = null;
  let sse = null;
  let hbTimer = null;
  let lastState = null;
  let currentFreezeId = null;
  let jointStepDeg = 1;
  let cartStepMm = 5;
  let authenticated = false;
  let mjpegErrors = 0;

  const $ = (id) => document.getElementById(id);

  async function api(path, method = "GET", body = null) {
    const opts = {
      method,
      credentials: "same-origin",
      headers: { "X-Tab-Nonce": TAB_NONCE },
    };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify({ ...body, tab_nonce: TAB_NONCE });
    }
    const resp = await fetch(path, opts);
    let data = {};
    try { data = await resp.json(); } catch (_) {}
    if (!resp.ok) {
      const err = new Error(data.message || data.code || `HTTP ${resp.status}`);
      err.status = resp.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  function showCmdFeedback(msg, isError = false) {
    const el = $("cmdFeedback");
    el.textContent = msg;
    el.style.color = isError ? "#fca5a5" : "#9aa4b2";
  }

  function setVideoSource() {
    const img = $("videoImg");
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    if (!authenticated) {
      img.removeAttribute("src");
      return;
    }
    $("transportBtn").textContent = streamMode === "mjpeg" ? "MJPEG" : "폴링(10fps)";
    if (streamMode === "mjpeg") {
      img.src = `/stream/${currentView}.mjpg?t=${Date.now()}`;
    } else {
      const fetchOne = () => {
        if (document.hidden || !authenticated) return;
        img.src = `/api/snapshot?view=${currentView}&t=${Date.now()}`;
      };
      fetchOne();
      pollTimer = setInterval(fetchOne, 120);
    }
  }

  function setupVideoErrorFallback() {
    const img = $("videoImg");
    img.addEventListener("load", () => { mjpegErrors = 0; });
    img.addEventListener("error", () => {
      if (!authenticated) return;
      mjpegErrors += 1;
      if (streamMode === "mjpeg" && mjpegErrors >= 2) {
        streamMode = "poll";
        setVideoSource();
      }
    });
  }

  function connectSSE() {
    if (sse) { sse.close(); sse = null; }
    if (!authenticated) return;
    sse = new EventSource(`/api/events?tab_nonce=${encodeURIComponent(TAB_NONCE)}`);
    sse.onmessage = (ev) => {
      try {
        const st = JSON.parse(ev.data);
        renderState(st);
      } catch (_) {}
    };
    sse.onerror = () => {
      // Reconnect handled by EventSource; verify auth status if repeatedly closed.
      api("/api/auth/status").then((s) => {
        if (s.pin_required && !s.authenticated) showLogin();
      }).catch(() => {});
    };
  }

  function startHeartbeat() {
    if (hbTimer) clearInterval(hbTimer);
    hbTimer = setInterval(() => {
      if (!authenticated) return;
      const visible = !document.hidden;
      api("/api/lock/heartbeat", "POST", { visible }).catch(() => {});
    }, 5000);
  }

  function showLogin() {
    authenticated = false;
    if (sse) { sse.close(); sse = null; }
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    $("loginPin").value = "";
    $("loginError").classList.add("hidden");
    $("loginOverlay").classList.remove("hidden");
    $("logoutBtn").classList.add("hidden");
    $("videoImg").removeAttribute("src");
  }

  function enterDashboard(pinRequired) {
    authenticated = true;
    $("loginOverlay").classList.add("hidden");
    $("logoutBtn").classList.toggle("hidden", !pinRequired);
    setVideoSource();
    connectSSE();
    startHeartbeat();
    api(`/api/state?tab_nonce=${encodeURIComponent(TAB_NONCE)}`).then(renderState).catch(() => {});
  }

  function populateModels(models, activeKey) {
    const sel = $("modelSelect");
    if (!models || !models.length) return;
    const keySig = models.map((m) => m.key).join(",");
    if (sel.dataset.sig !== keySig) {
      sel.innerHTML = "";
      models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.key;
        opt.textContent = m.label;
        sel.appendChild(opt);
      });
      sel.dataset.sig = keySig;
    }
    if (document.activeElement !== sel && activeKey) {
      sel.value = activeKey;
    }
  }

  function renderState(st) {
    lastState = st;
    const v = st.vision || {};
    const r = st.robot || {};
    const l = st.lock || {};

    // Mode pill
    const modeBadge = $("modeBadge");
    if (r.mock) {
      modeBadge.textContent = "MOCK";
      modeBadge.className = "pill pill-live";
    } else if (r.control_mode === "readonly") {
      modeBadge.textContent = "READONLY";
      modeBadge.className = "pill pill-warn";
    } else if (r.connected) {
      modeBadge.textContent = "REAL";
      modeBadge.className = "pill pill-ok";
    } else {
      modeBadge.textContent = "REAL(오프라인)";
      modeBadge.className = "pill pill-bad";
    }

    // Stop badge
    $("stopBadge").classList.toggle("hidden", !l.stop_latched && !r.stop_latched);

    // Camera badge
    const camBadge = $("camBadge");
    if (!v.connected) {
      camBadge.textContent = "D455F 오프라인";
      camBadge.className = "pill pill-bad";
    } else if (v.stale) {
      camBadge.textContent = `D455F STALE ${v.frame_age_s ?? "?"}s`;
      camBadge.className = "pill pill-warn";
    } else {
      camBadge.textContent = `D455F ${v.serial || ""}`.trim();
      camBadge.className = v.serial_ok === false ? "pill pill-bad" : "pill pill-ok";
    }

    // Robot badge
    const robotBadge = $("robotBadge");
    if (!r.bridge_online) {
      robotBadge.textContent = "브리지 오프라인";
      robotBadge.className = "pill pill-bad";
    } else if (!r.connected) {
      robotBadge.textContent = "E0509 미연결";
      robotBadge.className = "pill pill-warn";
    } else {
      const rsName = ROBOT_STATE_MAP[r.robot_state] || `S${r.robot_state}`;
      robotBadge.textContent = `E0509 ${rsName}${r.busy ? " · BUSY" : ""}`;
      robotBadge.className = r.robot_state === 1 ? "pill pill-ok" : "pill pill-warn";
    }

    // Owner / ARM / Online badges
    const ownerBadge = $("ownerBadge");
    if (l.holder_name) {
      ownerBadge.textContent = l.is_holder ? `제어권: 나(${l.holder_name})` : `제어권: ${l.holder_name}`;
      ownerBadge.className = l.is_holder ? "pill pill-live" : "pill pill-muted";
    } else {
      ownerBadge.textContent = "제어권: 없음";
      ownerBadge.className = "pill pill-muted";
    }
    const armBadge = $("armBadge");
    armBadge.textContent = l.armed ? `ARM ${Math.ceil(l.arm_remaining_s || 0)}s` : "DISARM";
    armBadge.className = l.armed ? "pill pill-warn" : "pill pill-muted";
    $("onlineBadge").textContent = `접속 ${l.online_count || 0}`;

    // Alarm banner
    const alm = r.alarm || {};
    const banner = $("alarmBanner");
    if (alm.level && alm.level >= 2) {
      banner.textContent = `알람 [${alm.level}/${alm.group}/${alm.index}] ${alm.msg || ""}`;
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    // Video message overlay
    const vmsg = $("videoOverlayMsg");
    if (!v.has_frame) {
      vmsg.textContent = v.error ? `카메라 오류: ${v.error}` : "영상 프레임 대기 중...";
      vmsg.classList.remove("hidden");
    } else if (v.stale) {
      vmsg.textContent = `영상 지연(STALE ${v.frame_age_s}s) · 재연결 대기`;
      vmsg.classList.remove("hidden");
    } else {
      vmsg.classList.add("hidden");
    }

    $("fpsLabel").textContent = `${(v.infer_fps ?? 0).toFixed(1)} fps`;
    $("inferLabel").textContent = v.infer_ms != null ? `${v.infer_ms.toFixed(1)} ms` : "-- ms";

    const cfg = v.config || {};
    populateModels(v.models, cfg.model_key);
    if (document.activeElement !== $("confSlider") && cfg.conf_thresh != null) {
      $("confSlider").value = cfg.conf_thresh;
      $("confVal").textContent = Number(cfg.conf_thresh).toFixed(2);
    }
    $("togMask").classList.toggle("active", Boolean(cfg.show_masks));
    $("togBox").classList.toggle("active", Boolean(cfg.show_boxes));
    $("togMarker").classList.toggle("active", Boolean(cfg.detect_markers));

    // SPEC-300 summary & depth
    const sumDec = $("summaryDecision");
    sumDec.textContent = v.summary_decision || "HOLD";
    sumDec.className = v.summary_decision === "PASS" ? "pill pill-ok" : "pill pill-hold";
    const holdEl = $("holdSummary");
    if (v.summary_decision === "PASS") {
      holdEl.textContent = "임계값 기준 통과";
      holdEl.className = "hold-summary ok";
    } else {
      const hr = v.first_hold_reason;
      holdEl.textContent = `HOLD · ${HOLD_LABELS[hr] || hr || "진단 대기"}`;
      holdEl.className = "hold-summary";
    }

    const ds = v.depth_stats;
    if (ds) {
      const pct = Math.round((ds.valid_ratio || 0) * 1000) / 10;
      $("depthValidLabel").textContent = `${pct.toFixed(1)}% (무효 ${(100 - pct).toFixed(1)}%)`;
      const bar = $("depthValidBar");
      bar.style.width = `${Math.min(100, pct)}%`;
      bar.className = `meter-fill ${pct >= 70 ? "ok" : pct >= 30 ? "" : "bad"}`;
      $("depthDetail").textContent = `Min-Z ${ds.min_z_m} m · 중앙값 ${ds.median_m ?? "--"} m · 최소 ${ds.min_m ?? "--"} m`;
    }

    const detList = $("detList");
    const dets = v.detections || [];
    if (!dets.length) {
      detList.innerHTML = `<div class="muted small">검출 객체 없음</div>`;
    } else {
      detList.innerHTML = dets.map((d) => {
        const gapStr = d.overlap_gap != null
          ? `겹침(${d.overlap_class} ${d.overlap_conf.toFixed(2)}) 차=${d.overlap_gap.toFixed(3)}`
          : "겹침 없음";
        const dpStr = d.depth_valid_ratio != null
          ? `깊이 ${(d.depth_valid_ratio * 100).toFixed(1)}% · ${d.depth_median_m ?? "--"}m`
          : "깊이 없음";
        const diagBadge = d.diagnostic_only ? `<span class="pill pill-muted">진단 후보</span>` : "";
        const reasons = (d.hold_reasons || []).map((k) => HOLD_LABELS[k] || k).join(", ");
        return `<div class="det-item">
          <div class="det-top">
            <span>${d.cls_name} <span class="mono">${d.conf.toFixed(3)}</span> ${diagBadge}</span>
            <span class="pill ${d.decision === "PASS" ? "pill-ok" : "pill-hold"}">${d.decision}</span>
          </div>
          <div class="det-sub">${gapStr} · ${dpStr}${d.mask_area_px ? ` · ${d.mask_area_px}px` : ""}</div>
          ${reasons ? `<div class="det-sub" style="color:#fde047">${reasons}</div>` : ""}
        </div>`;
      }).join("");
    }

    // Dataset stats
    const dst = st.dataset || {};
    const c = dst.counts || {};
    $("captureStats").textContent = `오늘 ${dst.total || 0}건 · PET:${c.pet || 0} CAN:${c.can || 0} OTHER:${c.other || 0} OOD:${c.ood_reject || 0}`;

    // Control lock
    const isLatched = Boolean(l.stop_latched || r.stop_latched);
    $("lockOwnerText").textContent = l.holder_name
      ? `보유자: ${l.holder_name} (${l.holder_ip || ""})${l.is_holder ? " · 현재 탭" : ""}`
      : "보유자: 없음";
    $("leaseTimer").textContent = l.holder_name ? `임대 ${Math.ceil(l.lease_remaining_s || 0)}s` : "비점유";
    $("armStatusText").textContent = isLatched
      ? `정지 잠금 중 (${l.stop_actor || r.stop_state?.actor || "?"})`
      : l.armed
        ? `ARM 활성 (세대 #${l.generation})`
        : "ARM 해제 (관측 전용)";

    $("acquireBtn").classList.toggle("hidden", Boolean(l.holder_name));
    $("takeoverBtn").classList.toggle("hidden", !l.holder_name || Boolean(l.is_holder));
    $("releaseBtn").classList.toggle("hidden", !l.is_holder);
    $("resetStopBtn").classList.toggle("hidden", !(l.is_holder && isLatched));

    const armBtn = $("armBtn");
    const canArm = Boolean(l.is_holder && !isLatched && r.control_mode === "live");
    armBtn.disabled = !canArm;
    armBtn.classList.toggle("armed", Boolean(l.armed));
    armBtn.textContent = l.armed ? "무장 해제 (DISARM)" : "모션 활성화 (ARM)";
    $("armCountdown").textContent = l.armed ? `${Math.ceil(l.arm_remaining_s || 0)}s` : "30s 감시";

    $("onlineUsers").innerHTML = (l.online_users || []).map((u) =>
      `<span class="online-chip ${u.is_holder ? "holder" : ""}">${u.name}${u.is_holder ? " ★" : ""}${u.visible ? "" : " (숨김)"}</span>`
    ).join("");

    // Robot telemetry
    $("robotStateText").textContent = r.connected
      ? `${ROBOT_STATE_MAP[r.robot_state] || r.robot_state} · gen ${r.generation ?? "-"}`
      : "미연결";
    const posj = r.posj_deg || [null, null, null, null, null, null];
    $("jointGrid").innerHTML = posj.map((val, i) =>
      `<div class="joint-cell"><span class="muted">J${i + 1}</span><span class="mono">${val != null ? val.toFixed(2) + "°" : "--"}</span></div>`
    ).join("");
    const fl = r.fk_flange_mm || r.posx_mm_deg;
    $("flangeXyz").textContent = fl ? `${fl[0].toFixed(0)}, ${fl[1].toFixed(0)}, ${fl[2].toFixed(0)} mm` : "--";
    const tcp = r.fk_tcp_mm;
    $("tcpXyz").textContent = tcp ? `${tcp[0].toFixed(0)}, ${tcp[1].toFixed(0)}, ${tcp[2].toFixed(0)} mm` : "--";
    $("drlAlarm").textContent = `${DRL_STATE_MAP[r.drl_state] || r.drl_state || "--"} / ${alm.index || 0}`;
    const g = r.gripper || {};
    $("gripperReadout").textContent = g.pulse != null ? `p${g.pulse} · ${g.current_ma ?? "--"}mA` : `코드 ${g.status_code ?? "--"}`;

    const rosBadge = $("rosRemoteBadge");
    const rosOn = Boolean(r.ros_cmd_enabled);
    rosBadge.textContent = rosOn ? "허용" : "차단";
    rosBadge.className = rosOn ? "pill pill-live" : "pill pill-muted";
    $("rosRemoteToggleBtn").textContent = rosOn ? "원격 차단" : "원격 허용";
    $("rosDomainBadge").textContent = `DOMAIN ${r.ros_domain_id ?? 0}`;
    const rcmds = (r.recent_ros_cmds || []).slice().reverse().slice(0, 6);
    $("rosCmdLog").innerHTML = rcmds.length
      ? rcmds.map((c) => `<div>${(c.ts || "").slice(11, 19)} ${c.ok ? "OK" : "ERR"} ${c.op} ${c.detail || ""}</div>`).join("")
      : "수신 기록 없음";

    const sv = $("stopVerifyRow");
    const ss = r.stop_state || {};
    if (isLatched) {
      sv.classList.remove("hidden");
      sv.textContent = `정지 확인: 접수=${ss.accepted ? "OK" : "-"} · 팔정지=${ss.arm_stopped ? "OK" : "대기"} · DRL유휴=${ss.drl_idle ? "OK" : "대기"} · 그리퍼=${ss.gripper_verified ? "OK" : "미확인"}`;
    } else {
      sv.classList.add("hidden");
    }

    // Control drawer gating
    const unlocked = Boolean(l.is_holder && l.armed && !isLatched && r.control_mode === "live");
    $("drawerLockHint").textContent = unlocked ? "활성" : "잠김";
    $("drawerLockHint").className = unlocked ? "pill pill-warn" : "pill pill-muted";
    document.querySelectorAll(".btn-jog").forEach((b) => {
      if (b.id === "gripReadBtn") {
        b.disabled = !(l.is_holder && !isLatched);
      } else {
        b.disabled = !unlocked || Boolean(r.busy);
      }
    });

    // Audit log
    const logs = (st.audit || []).slice().reverse();
    $("logCount").textContent = String(logs.length);
    $("auditLog").innerHTML = logs.map((row) => {
      const t = (row.ts || "").slice(11, 19);
      const cls = row.level === "error" ? "log-error" : row.level === "warn" ? "log-warn" : "";
      return `<div class="log-row ${cls}"><span class="mono muted">${t}</span><span>${row.actor}</span><span>${row.action} ${row.detail}</span></div>`;
    }).join("");
  }

  function buildJointJogGrid() {
    const grid = $("jointJogGrid");
    grid.innerHTML = "";
    for (let j = 0; j < 6; j++) {
      const pair = document.createElement("div");
      pair.className = "jog-pair";
      const minus = document.createElement("button");
      minus.type = "button";
      minus.className = "btn btn-jog";
      minus.textContent = `-`;
      minus.dataset.jidx = String(j);
      minus.dataset.dir = "-1";
      const lbl = document.createElement("span");
      lbl.className = "jlabel";
      lbl.textContent = `J${j + 1}`;
      const plus = document.createElement("button");
      plus.type = "button";
      plus.className = "btn btn-jog";
      plus.textContent = `+`;
      plus.dataset.jidx = String(j);
      plus.dataset.dir = "1";
      pair.append(minus, lbl, plus);
      grid.appendChild(pair);
    }
    grid.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const j_idx = Number(btn.dataset.jidx);
        const delta_deg = Number(btn.dataset.dir) * jointStepDeg;
        const vel_dps = Number($("velSlider").value);
        sendRobotCmd("/api/robot/jog_joint", { j_idx, delta_deg, vel_dps, acc_dps2: vel_dps * 2 });
      });
    });
  }

  async function sendRobotCmd(path, body) {
    try {
      const payload = { ...body, generation: lastState?.lock?.generation };
      const res = await api(path, "POST", payload);
      showCmdFeedback(`접수: ${path.split("/").pop()} (${res.cmd_id || "ok"})`);
    } catch (err) {
      showCmdFeedback(`거부: ${err.message}`, true);
    }
  }

  function bindEvents() {
    // Login form
    $("loginForm").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const pin = $("loginPin").value.trim();
      $("loginError").classList.add("hidden");
      try {
        await api("/api/auth/login", "POST", { pin });
        $("loginPin").value = "";
        enterDashboard(true);
      } catch (err) {
        $("loginError").textContent = err.message;
        $("loginError").classList.remove("hidden");
      }
    });

    $("logoutBtn").addEventListener("click", async () => {
      await api("/api/auth/logout", "POST", {}).catch(() => {});
      showLogin();
    });

    // Immediate universal STOP
    $("stopBtn").addEventListener("click", async () => {
      try {
        await api("/api/robot/estop", "POST", { reason: "web_stop_button" });
        showCmdFeedback("웹 정지 요청 전송됨", true);
      } catch (err) {
        showCmdFeedback(`정지 요청 실패: ${err.message}`, true);
      }
    });

    // View tabs
    document.querySelectorAll(".tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        currentView = tab.dataset.view;
        setVideoSource();
      });
    });

    $("transportBtn").addEventListener("click", () => {
      streamMode = streamMode === "mjpeg" ? "poll" : "mjpeg";
      setVideoSource();
    });

    // Vision controls
    $("modelSelect").addEventListener("change", (ev) => {
      api("/api/vision/config", "POST", { model_key: ev.target.value }).catch((e) => showCmdFeedback(e.message, true));
    });
    $("confSlider").addEventListener("input", (ev) => {
      $("confVal").textContent = Number(ev.target.value).toFixed(2);
    });
    $("confSlider").addEventListener("change", (ev) => {
      api("/api/vision/config", "POST", { conf_thresh: Number(ev.target.value) }).catch((e) => showCmdFeedback(e.message, true));
    });
    document.querySelectorAll("[data-conf]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = Number(btn.dataset.conf);
        $("confSlider").value = val;
        $("confVal").textContent = val.toFixed(2);
        api("/api/vision/config", "POST", { conf_thresh: val }).catch((e) => showCmdFeedback(e.message, true));
      });
    });
    $("togMask").addEventListener("click", () => api("/api/vision/config", "POST", { show_masks: !lastState?.vision?.config?.show_masks }).catch(() => {}));
    $("togBox").addEventListener("click", () => api("/api/vision/config", "POST", { show_boxes: !lastState?.vision?.config?.show_boxes }).catch(() => {}));
    $("togMarker").addEventListener("click", () => api("/api/vision/config", "POST", { detect_markers: !lastState?.vision?.config?.detect_markers }).catch(() => {}));

    // Dataset freeze-then-commit
    $("freezeBtn").addEventListener("click", async () => {
      try {
        const res = await api("/api/dataset/freeze", "POST", {});
        currentFreezeId = res.freeze_id;
        $("freezePreview").src = `${res.preview_url}?t=${Date.now()}`;
        $("freezeMeta").textContent = `frame #${res.frame_id} · gen ${res.camera_gen} · 검출 ${(res.detections || []).length}건`;
        $("freezeBox").classList.remove("hidden");
      } catch (err) {
        $("captureMsg").textContent = `고정 실패: ${err.message}`;
      }
    });
    $("cancelFreezeBtn").addEventListener("click", () => {
      currentFreezeId = null;
      $("freezeBox").classList.add("hidden");
    });
    document.querySelectorAll("[data-commit-label]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!currentFreezeId) return;
        try {
          const res = await api("/api/dataset/commit", "POST", {
            freeze_id: currentFreezeId,
            label: btn.dataset.commitLabel,
            note: $("captureNote").value.trim(),
          });
          currentFreezeId = null;
          $("freezeBox").classList.add("hidden");
          $("captureMsg").textContent = `저장 완료: ${res.folder}`;
        } catch (err) {
          $("captureMsg").textContent = `저장 실패: ${err.message}`;
        }
      });
    });
    document.querySelectorAll("[data-quick-label]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const res = await api("/api/dataset/capture", "POST", {
            label: btn.dataset.quickLabel,
            note: $("captureNote").value.trim(),
          });
          $("captureMsg").textContent = `저장 완료: ${res.folder}`;
        } catch (err) {
          $("captureMsg").textContent = `저장 실패: ${err.message}`;
        }
      });
    });

    // Lock / Takeover / ARM
    $("acquireBtn").addEventListener("click", async () => {
      try {
        await api("/api/lock/acquire", "POST", {});
        showCmdFeedback("제어권을 획득했습니다.");
      } catch (err) {
        showCmdFeedback(err.message, true);
      }
    });
    $("releaseBtn").addEventListener("click", () => api("/api/lock/release", "POST", {}).catch(() => {}));
    $("takeoverBtn").addEventListener("click", () => {
      $("takeoverError").classList.add("hidden");
      $("takeoverPin").value = "";
      $("takeoverModal").classList.remove("hidden");
    });
    $("takeoverCancelBtn").addEventListener("click", () => $("takeoverModal").classList.add("hidden"));
    $("takeoverForm").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        await api("/api/lock/takeover", "POST", { pin: $("takeoverPin").value.trim() });
        $("takeoverModal").classList.add("hidden");
        showCmdFeedback("제어권을 인수했습니다. ARM은 해제된 상태입니다.");
      } catch (err) {
        $("takeoverError").textContent = err.message;
        $("takeoverError").classList.remove("hidden");
      }
    });
    $("armBtn").addEventListener("click", () => {
      const next = !lastState?.lock?.armed;
      api("/api/robot/arm", "POST", { armed: next }).catch((e) => showCmdFeedback(e.message, true));
    });
    $("resetStopBtn").addEventListener("click", () => {
      api("/api/robot/reset_stop", "POST", {}).catch((e) => showCmdFeedback(e.message, true));
    });
    $("rosRemoteToggleBtn").addEventListener("click", () => {
      const next = !Boolean(lastState?.robot?.ros_cmd_enabled);
      api("/api/robot/ros_cmd_mode", "POST", { enabled: next }).catch((e) => showCmdFeedback(e.message, true));
    });

    // Step chips & speed
    document.querySelectorAll("[data-jstep]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-jstep]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        jointStepDeg = Number(btn.dataset.jstep);
      });
    });
    document.querySelectorAll("[data-cstep]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-cstep]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        cartStepMm = Number(btn.dataset.cstep);
      });
    });
    $("velSlider").addEventListener("input", (ev) => { $("velVal").textContent = ev.target.value; });

    document.querySelectorAll("[data-cart]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [sx, sy, sz] = btn.dataset.cart.split(",").map(Number);
        sendRobotCmd("/api/robot/jog_cartesian", {
          dx_mm: sx * cartStepMm,
          dy_mm: sy * cartStepMm,
          dz_mm: sz * cartStepMm,
        });
      });
    });

    $("gripOpenBtn").addEventListener("click", () => {
      sendRobotCmd("/api/robot/gripper", { action: "open", pulse: 0, current_ma: 450 });
    });
    $("gripCloseBtn").addEventListener("click", () => {
      sendRobotCmd("/api/robot/gripper", {
        action: "close",
        pulse: Number($("gripPulse").value),
        current_ma: Number($("gripCurrent").value),
      });
    });
    $("gripReadBtn").addEventListener("click", () => {
      sendRobotCmd("/api/robot/gripper", { action: "read" });
    });
    $("homeBtn").addEventListener("click", () => $("homeModal").classList.remove("hidden"));
    $("homeCancelBtn").addEventListener("click", () => $("homeModal").classList.add("hidden"));
    $("homeConfirmBtn").addEventListener("click", () => {
      $("homeModal").classList.add("hidden");
      sendRobotCmd("/api/robot/preset", { name: "home", vel_dps: 15, acc_dps2: 30 });
    });

    // Drop ARM automatically when tab becomes hidden or loses window focus safety.
    document.addEventListener("visibilitychange", () => {
      if (authenticated && document.hidden && lastState?.lock?.is_holder) {
        api("/api/lock/heartbeat", "POST", { visible: false }).catch(() => {});
      }
    });
    window.addEventListener("pointercancel", () => {
      if (authenticated && lastState?.lock?.is_holder && lastState?.lock?.armed) {
        api("/api/robot/arm", "POST", { armed: false }).catch(() => {});
      }
    });
  }

  async function init() {
    buildJointJogGrid();
    setupVideoErrorFallback();
    bindEvents();
    try {
      const st = await api("/api/auth/status");
      if (!st.pin_required || st.authenticated) {
        enterDashboard(Boolean(st.pin_required));
      } else {
        showLogin();
      }
    } catch (_) {
      showLogin();
    }
  }

  init();
})();
