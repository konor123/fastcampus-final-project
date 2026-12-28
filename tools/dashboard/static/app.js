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
  let sortTargetCls = "auto";
  let selectedTarget = null;
  let lastSortPayload = null;
  let pendingCalibPayload = null;

  const BIN_META = [
    { cls: "pet", label: "PET #0" },
    { cls: "can", label: "CAN #1" },
    { cls: "other", label: "OTHER #2" },
  ];
  const PHASE_ORDER = ["PREFLIGHT", "VERIFY", "VIEW2", "GRASP", "THROW", "RETURN_HOME"];
  const PHASE_MAP = {
    STARTING: 0,
    PREFLIGHT: 0,
    HOME: 0,
    SCAN: 1,
    VERIFY: 1,
    VIEW2: 2,
    STEREO: 2,
    PREOPEN: 3,
    GRASP: 3,
    GRASP_VERIFY: 3,
    STAGE_A_SWING: 4,
    THROW: 4,
    POST_VERIFY: 5,
    RETURN_HOME: 5,
    DONE: 6,
  };
  const ARTIFACT_TITLES = {
    view2: "View 2 정밀 위치 검출",
    verify_after: "파지 후 VERIFY 촬영",
    landing_contact: "착지 카메라 충격 시트",
    landing_post: "착지 후 정지 영상",
    post_bin: "투척 후 통 확인",
    post_table: "투척 후 작업대",
    scan_pet: "PET #0 통 스캔 오버레이",
    scan_can: "CAN #1 통 스캔 오버레이",
    scan_other: "OTHER #2 통 스캔 오버레이",
  };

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

    // SPEC-300 summary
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

    const detList = $("detList");
    const dets = v.detections || [];
    const dispConf = Number(cfg.conf_thresh ?? 0.5);
    const visDets = dets.filter((d) => Number(d.conf) >= dispConf);
    renderVideoSelectOverlay(v, visDets);
    renderSelectedBar(v, r, l);

    if (!dets.length) {
      detList.textContent = "";
      const empty = document.createElement("div");
      empty.className = "muted small";
      empty.textContent = "검출 객체 없음";
      detList.appendChild(empty);
    } else {
      detList.textContent = "";
      dets.forEach((d) => {
        const item = document.createElement("div");
        const isSel = isDetMatchingSelection(d);
        item.className = `det-item${isSel ? " selected" : ""}`;
        item.addEventListener("click", () => selectByDetIdx(d.det_idx));

        const top = document.createElement("div");
        top.className = "det-top";
        const left = document.createElement("span");
        left.textContent = `${d.cls_name} ${Number(d.conf).toFixed(3)} `;
        if (d.diagnostic_only) {
          const db = document.createElement("span");
          db.className = "pill pill-muted";
          db.textContent = "진단 후보";
          left.appendChild(db);
        }
        const dec = document.createElement("span");
        dec.className = `pill ${d.decision === "PASS" ? "pill-ok" : "pill-hold"}`;
        dec.textContent = d.decision;
        top.append(left, dec);

        const sub = document.createElement("div");
        sub.className = "det-sub";
        const gapStr = d.overlap_gap != null
          ? `겹침(${d.overlap_class} ${Number(d.overlap_conf).toFixed(2)}) 차=${Number(d.overlap_gap).toFixed(3)}`
          : "겹침 없음";
        const dpStr = d.depth_valid_ratio != null
          ? `깊이 ${(d.depth_valid_ratio * 100).toFixed(1)}% · ${d.depth_median_m ?? "--"}m`
          : "깊이 없음";
        const xyStr = Array.isArray(d.est_base_xy_mm)
          ? ` · (${d.est_base_xy_mm[0].toFixed(0)}, ${d.est_base_xy_mm[1].toFixed(0)})mm${d.in_grasp_zone ? "" : " [범위밖]"}`
          : "";
        sub.textContent = `${gapStr} · ${dpStr}${d.mask_area_px ? ` · ${d.mask_area_px}px` : ""}${xyStr}`;
        item.append(top, sub);

        const reasons = (d.hold_reasons || []).map((k) => HOLD_LABELS[k] || k).join(", ");
        if (reasons) {
          const rEl = document.createElement("div");
          rEl.className = "det-sub";
          rEl.style.color = "#fde047";
          rEl.textContent = reasons;
          item.appendChild(rEl);
        }
        detList.appendChild(item);
      });
    }

    renderSortPanel(r, l);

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

  function isDetMatchingSelection(d) {
    if (!selectedTarget || !d) return false;
    if (String(d.cls_name) !== String(selectedTarget.cls_name)) return false;
    const cx = d.cx != null ? Number(d.cx) : (Number(d.xyxy[0]) + Number(d.xyxy[2])) * 0.5;
    const cy = d.cy != null ? Number(d.cy) : (Number(d.xyxy[1]) + Number(d.xyxy[3])) * 0.5;
    return Math.hypot(cx - selectedTarget.cx, cy - selectedTarget.cy) <= 65;
  }

  function renderVideoSelectOverlay(v, visDets) {
    const svg = $("videoSelectSvg");
    const size = Array.isArray(v.image_size) && v.image_size.length === 2 ? v.image_size : [1280, 800];
    svg.setAttribute("viewBox", `0 0 ${size[0]} ${size[1]}`);
    const interactive = currentView !== "depth" && Boolean(v.has_frame);
    svg.classList.toggle("disabled", !interactive);
    svg.textContent = "";
    if (!interactive) return;

    const NS = "http://www.w3.org/2000/svg";
    visDets.forEach((d) => {
      const [x1, y1, x2, y2] = d.xyxy.map(Number);
      const w = Math.max(4, x2 - x1);
      const h = Math.max(4, y2 - y1);
      const active = isDetMatchingSelection(d);
      const inZone = d.in_grasp_zone !== false;

      const rect = document.createElementNS(NS, "rect");
      rect.setAttribute("x", String(x1));
      rect.setAttribute("y", String(y1));
      rect.setAttribute("width", String(w));
      rect.setAttribute("height", String(h));
      rect.setAttribute("rx", "6");
      rect.setAttribute("class", `sel-box ${inZone ? "in-zone" : "out-zone"}${active ? " active" : ""}`);
      rect.dataset.detIdx = String(d.det_idx ?? "");
      rect.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectByDetIdx(d.det_idx);
      });
      svg.appendChild(rect);

      if (active) {
        const cx = (x1 + x2) * 0.5;
        const cy = (y1 + y2) * 0.5;
        const l1 = document.createElementNS(NS, "line");
        l1.setAttribute("x1", String(cx - 18));
        l1.setAttribute("y1", String(cy));
        l1.setAttribute("x2", String(cx + 18));
        l1.setAttribute("y2", String(cy));
        l1.setAttribute("class", "sel-reticle");
        const l2 = document.createElementNS(NS, "line");
        l2.setAttribute("x1", String(cx));
        l2.setAttribute("y1", String(cy - 18));
        l2.setAttribute("x2", String(cx));
        l2.setAttribute("y2", String(cy + 18));
        l2.setAttribute("class", "sel-reticle");
        svg.append(l1, l2);

        const lbl = Array.isArray(selectedTarget.est_base_xy_mm)
          ? `선택 ${selectedTarget.cls_name} (${selectedTarget.est_base_xy_mm[0].toFixed(0)},${selectedTarget.est_base_xy_mm[1].toFixed(0)})`
          : `선택 ${selectedTarget.cls_name}`;
        const tw = Math.max(120, lbl.length * 13 + 18);
        const by = Math.max(8, y1 - 36);
        const bg = document.createElementNS(NS, "rect");
        bg.setAttribute("x", String(x1));
        bg.setAttribute("y", String(by));
        bg.setAttribute("width", String(tw));
        bg.setAttribute("height", "30");
        bg.setAttribute("class", "sel-label-bg");
        const tx = document.createElementNS(NS, "text");
        tx.setAttribute("x", String(x1 + 9));
        tx.setAttribute("y", String(by + 22));
        tx.setAttribute("class", "sel-label-txt");
        tx.textContent = lbl;
        svg.append(bg, tx);
      }
    });
  }

  function showSelMsg(msg, isError = false) {
    const el = $("selMsg");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.style.color = isError ? "#fca5a5" : "#9aa4b2";
    el.classList.remove("hidden");
  }

  function renderSelectedBar(v, r, l) {
    const isLatched = Boolean(l.stop_latched || r.stop_latched);
    const unlocked = Boolean(l.is_holder && l.armed && !isLatched && r.control_mode === "live" && !r.busy);
    if (!selectedTarget) {
      $("selectedEmptyHint").classList.remove("hidden");
      $("selectedContent").classList.add("hidden");
      $("selectedEmptyHint").textContent = v.table_view_ready
        ? "카메라 화면의 쓰레기 상자나 우측 검출 목록을 눌러 던질 대상을 선택하세요."
        : `카메라 선택은 작업대 하향 정지 자세에서 가능합니다 (${v.table_view_reason || "대기 중"}).`;
      $("selThrowBtn").disabled = true;
      return;
    }
    $("selectedEmptyHint").classList.add("hidden");
    $("selectedContent").classList.remove("hidden");
    $("selClassBadge").textContent = `${selectedTarget.cls_name.toUpperCase()} ${(selectedTarget.conf * 100).toFixed(0)}%`;
    const xy = selectedTarget.est_base_xy_mm;
    $("selCoordText").textContent = Array.isArray(xy)
      ? `(${xy[0].toFixed(1)}, ${xy[1].toFixed(1)}) mm`
      : "좌표 미확인";
    const zb = $("selZoneBadge");
    if (selectedTarget.in_grasp_zone) {
      zb.textContent = "파지 가능";
      zb.className = "pill pill-ok";
    } else {
      zb.textContent = "파지 범위 밖";
      zb.className = "pill pill-bad";
    }
    $("selWarnBadge").classList.toggle("hidden", !selectedTarget.ambiguous_neighbor);

    const destOverride = $("selDestOverride").value;
    const effBin = destOverride || selectedTarget.cls_name;
    const binReady = Boolean((r.sort_bins || {})[effBin]?.stage_a_ready);
    const btn = $("selThrowBtn");
    btn.disabled = !(unlocked && selectedTarget.in_grasp_zone && binReady);
    btn.title = !binReady ? `${effBin.toUpperCase()} 통의 보정(Stage A)이 필요합니다.` : "";
  }

  function renderSortPanel(r, l) {
    const isLatched = Boolean(l.stop_latched || r.stop_latched);
    const sj = r.sort_job || {};
    const running = Boolean(sj.running);
    const busy = Boolean(r.busy || running);
    const unlocked = Boolean(l.is_holder && l.armed && !isLatched && r.control_mode === "live" && !busy);
    const bins = r.sort_bins || {};

    const sb = $("sortStateBadge");
    if (running) {
      sb.textContent = `실행 중 · ${sj.phase || "RUN"}`;
      sb.className = "pill pill-warn";
    } else if (sj.ok === true) {
      sb.textContent = "완료";
      sb.className = "pill pill-ok";
    } else if (sj.ok === false) {
      sb.textContent = sj.phase || "실패";
      sb.className = "pill pill-bad";
    } else {
      sb.textContent = "대기";
      sb.className = "pill pill-muted";
    }

    const binGrid = $("binStatusGrid");
    binGrid.textContent = "";
    BIN_META.forEach(({ cls, label }) => {
      const info = bins[cls] || {};
      const card = document.createElement("div");
      card.className = `bin-card${info.stage_a_ready ? " ready" : info.stale_stage_a ? " stale" : ""}`;

      const top = document.createElement("div");
      top.className = "bin-top";
      const nameSpan = document.createElement("span");
      nameSpan.textContent = label;
      const stSpan = document.createElement("span");
      if (info.stage_a_ready) {
        stSpan.className = "pill pill-ok";
        stSpan.textContent = "완료";
      } else if (info.stale_stage_a) {
        stSpan.className = "pill pill-warn";
        stSpan.textContent = "재보정";
      } else if (info.scan_ready) {
        stSpan.className = "pill pill-warn";
        stSpan.textContent = "스캔만";
      } else {
        stSpan.className = "pill pill-muted";
        stSpan.textContent = "미보정";
      }
      top.append(nameSpan, stSpan);

      const meta = document.createElement("div");
      meta.className = "bin-meta mono";
      if (info.stage_a_ready) {
        meta.textContent = `R=${info.R_bin_m ?? "?"} v=${info.vel_scale ?? "?"}`;
      } else if (info.scan_ready) {
        meta.textContent = `R=${info.R_bin_m ?? "?"} (A대기)`;
      } else {
        meta.textContent = "스캔 필요";
      }

      const acts = document.createElement("div");
      acts.className = "bin-actions";
      const bScan = document.createElement("button");
      bScan.type = "button";
      bScan.className = "btn btn-xs";
      bScan.textContent = "스캔";
      bScan.disabled = !unlocked;
      bScan.addEventListener("click", () => requestCalibrationJob("scan_bin", cls));

      const bSa = document.createElement("button");
      bSa.type = "button";
      bSa.className = "btn btn-xs";
      bSa.textContent = "보정";
      bSa.disabled = !unlocked || !info.scan_ready;
      bSa.addEventListener("click", () => requestCalibrationJob("stage_a", cls));

      const bBoth = document.createElement("button");
      bBoth.type = "button";
      bBoth.className = "btn btn-xs";
      bBoth.textContent = "일괄";
      bBoth.disabled = !unlocked;
      bBoth.addEventListener("click", () => requestCalibrationJob("calibrate_bin", cls));
      acts.append(bScan, bSa, bBoth);

      card.append(top, meta, acts);
      binGrid.appendChild(card);
    });

    const autoReady = sortTargetCls === "auto"
      ? Object.values(bins).some((b) => b.stage_a_ready)
      : Boolean(bins[sortTargetCls]?.stage_a_ready);
    $("sortAutoRunBtn").disabled = !(unlocked && autoReady);
    $("sortRepeatBtn").disabled = !(unlocked && lastSortPayload !== null);
    $("sortRunningWarn").classList.toggle("hidden", !running);

    const phIdx = PHASE_MAP[sj.phase] ?? -1;
    $("sortStepper").querySelectorAll("span").forEach((el, i) => {
      el.classList.remove("done", "active");
      if (sj.phase === "DONE") {
        el.classList.add("done");
      } else if (running) {
        if (i < phIdx) el.classList.add("done");
        else if (i === phIdx) el.classList.add("active");
      } else if (i < phIdx) {
        el.classList.add("done");
      }
    });
    $("sortPhaseMsg").textContent = sj.message || (running ? sj.phase : "대기 중");
    if (running && sj.started_at) {
      const sec = Math.max(0, Math.floor((Date.now() - Date.parse(sj.started_at)) / 1000));
      $("sortElapsed").textContent = `${sec}s`;
    } else if (sj.started_at && sj.finished_at) {
      const sec = Math.max(0, (Date.parse(sj.finished_at) - Date.parse(sj.started_at)) / 1000);
      $("sortElapsed").textContent = `${sec.toFixed(1)}s`;
    } else {
      $("sortElapsed").textContent = "";
    }

    const resEl = $("sortResultSummary");
    if (sj.finished_at && !running) {
      resEl.classList.remove("hidden");
      resEl.classList.toggle("err", sj.ok === false);
      const resObj = sj.result || {};
      const parts = [];
      parts.push(sj.ok ? "성공" : `종료(code=${sj.exit_code ?? "?"})`);
      if (resObj.target_cls) parts.push(`대상=${resObj.target_cls}`);
      if (resObj.v_flange_peak_mps != null) parts.push(`v=${resObj.v_flange_peak_mps}m/s`);
      if (resObj.fired != null) parts.push(`fired=${resObj.fired}`);
      if (resObj.grasp_verify) {
        const gv = resObj.grasp_verify;
        parts.push(`파지확인=${gv.pulse_ok && gv.cur_ok && gv.lift_hold_ok && gv.vision_ok !== false ? "OK" : "FAIL"}`);
      }
      if (sj.error) parts.push(sj.error);
      resEl.textContent = parts.join(" · ");
    } else {
      resEl.classList.add("hidden");
    }

    $("sortLogTail").textContent = (sj.log_tail || []).join("\n") || "로그 없음";
  }

  function readOptionalNum(id) {
    const raw = $(id).value.trim();
    if (!raw) return null;
    const v = Number(raw);
    return Number.isFinite(v) ? v : null;
  }

  function buildThrowParams(targetCls, extra = {}) {
    const p = {
      kind: "pick_and_throw",
      target_cls: targetCls,
      grasp_current_ma: Number($("tuneGraspMa").value || 300),
      open_current_ma: Number($("tuneOpenMa").value || 300),
      target_match_radius_mm: Number($("tuneMatchRadius").value || 125),
      landing_cam_rotate: Number($("tuneLandingRot").value || 0),
      landing_cam_enabled: Boolean($("tuneLandingEnabled").checked),
      require_vision_verify: Boolean($("tuneRequireVision").checked),
      ...extra,
    };
    const vs = readOptionalNum("tuneVelScale");
    if (vs !== null) p.vel_scale_override = vs;
    const tj = readOptionalNum("tuneTrigJ5");
    if (tj !== null) p.trig_j5_override = tj;
    const gz = readOptionalNum("tuneGraspZ");
    if (gz !== null) p.grasp_z_override = gz;
    const nh = readOptionalNum("tuneNominalH");
    if (nh !== null) p.nominal_height_mm = nh;
    return p;
  }

  function requestCalibrationJob(kind, binCls) {
    const payload = {
      kind,
      bin_cls: binCls,
      profile: $("tuneProfile").value,
    };
    const kDrag = readOptionalNum("tuneKDrag");
    if (kDrag !== null) payload.k_drag = kDrag;
    const vEff = readOptionalNum("tuneVEff");
    if (vEff !== null) payload.v_eff = vEff;
    const tauLead = readOptionalNum("tuneTauLead");
    if (tauLead !== null) payload.tau_lead_s = tauLead;
    const tauGrip = readOptionalNum("tuneTauGrip");
    if (tauGrip !== null) payload.tau_gripper_s = tauGrip;
    if (kind === "scan_bin") {
      startSortJob(payload);
      return;
    }
    pendingCalibPayload = payload;
    $("calibConfirmTitle").textContent = `${binCls.toUpperCase()} 통 ${kind === "stage_a" ? "빈손 보정(Stage A)" : "스캔+빈손 보정"} 확인`;
    $("calibConfirmDesc").textContent = "Stage A는 실제로 빈손 투척 스윙을 수행하며 기존 보정 캐시를 무효화한 뒤 진행합니다. 작업 반경이 비어 있는지 확인하세요.";
    $("calibConfirmModal").classList.remove("hidden");
  }

  async function startSortJob(payload) {
    try {
      const sendBody = { ...payload, generation: lastState?.lock?.generation };
      const res = await api("/api/sort/start", "POST", sendBody);
      lastSortPayload = { ...payload };
      showCmdFeedback(`분리배출 접수: ${payload.kind} (${res.job_id || "ok"})`);
      showSelMsg("");
    } catch (err) {
      showCmdFeedback(`분리배출 거부: ${err.message}`, true);
      showSelMsg(err.message, true);
    }
  }

  async function selectByPixel(u, v) {
    try {
      const res = await api("/api/sort/select", "POST", { u, v });
      selectedTarget = res.selection;
      showSelMsg("");
      if (lastState) renderState(lastState);
    } catch (err) {
      selectedTarget = null;
      showSelMsg(err.message, true);
      if (lastState) renderState(lastState);
    }
  }

  async function selectByDetIdx(detIdx) {
    if (detIdx == null) return;
    try {
      const res = await api("/api/sort/select", "POST", { det_idx: Number(detIdx) });
      selectedTarget = res.selection;
      showSelMsg("");
      if (lastState) renderState(lastState);
    } catch (err) {
      selectedTarget = null;
      showSelMsg(err.message, true);
      if (lastState) renderState(lastState);
    }
  }

  function openArtifact(key) {
    $("artifactModalTitle").textContent = ARTIFACT_TITLES[key] || key;
    $("artifactModalErr").classList.add("hidden");
    const img = $("artifactModalImg");
    img.classList.remove("hidden");
    img.onerror = () => {
      img.classList.add("hidden");
      $("artifactModalErr").textContent = "해당 결과 이미지가 아직 없습니다.";
      $("artifactModalErr").classList.remove("hidden");
    };
    img.src = `/api/sort/artifact/${encodeURIComponent(key)}?t=${Date.now()}`;
    $("artifactModal").classList.remove("hidden");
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

    // Click-to-select on SVG overlay (empty space clears selection).
    $("videoSelectSvg").addEventListener("click", (ev) => {
      if (ev.target && ev.target.classList && ev.target.classList.contains("sel-box")) return;
      const svg = $("videoSelectSvg");
      const ctm = svg.getScreenCTM && svg.getScreenCTM();
      if (!ctm) return;
      const pt = svg.createSVGPoint();
      pt.x = ev.clientX;
      pt.y = ev.clientY;
      const loc = pt.matrixTransform(ctm.inverse());
      selectByPixel(loc.x, loc.y);
    });
    $("selClearBtn").addEventListener("click", () => {
      selectedTarget = null;
      showSelMsg("");
      if (lastState) renderState(lastState);
    });
    $("selDestOverride").addEventListener("change", () => {
      if (lastState) renderState(lastState);
    });
    $("selThrowBtn").addEventListener("click", () => {
      if (!selectedTarget) return;
      const destOv = $("selDestOverride").value;
      const extra = { target_xy_mm: selectedTarget.est_base_xy_mm };
      if (destOv) extra.dest_bin_cls = destOv;
      startSortJob(buildThrowParams(selectedTarget.cls_name, extra));
    });

    // Sort runner buttons & modals
    document.querySelectorAll("[data-sort-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-sort-target]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        sortTargetCls = btn.dataset.sortTarget;
        if (lastState) renderState(lastState);
      });
    });
    $("sortAutoRunBtn").addEventListener("click", () => {
      startSortJob(buildThrowParams(sortTargetCls));
    });
    $("sortRepeatBtn").addEventListener("click", () => {
      if (!lastSortPayload) return;
      startSortJob({ ...lastSortPayload });
    });
    $("calibCancelBtn").addEventListener("click", () => {
      pendingCalibPayload = null;
      $("calibConfirmModal").classList.add("hidden");
    });
    $("calibConfirmBtn").addEventListener("click", () => {
      const p = pendingCalibPayload;
      pendingCalibPayload = null;
      $("calibConfirmModal").classList.add("hidden");
      if (p) startSortJob(p);
    });
    document.querySelectorAll("[data-artifact]").forEach((btn) => {
      btn.addEventListener("click", () => openArtifact(btn.dataset.artifact));
    });
    $("artifactCloseBtn").addEventListener("click", () => $("artifactModal").classList.add("hidden"));

    // Drop ARM automatically when tab becomes hidden.
    document.addEventListener("visibilitychange", () => {
      if (authenticated && document.hidden && lastState?.lock?.is_holder) {
        api("/api/lock/heartbeat", "POST", { visible: false }).catch(() => {});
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
