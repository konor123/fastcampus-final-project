(() => {
  "use strict";

  const CLASS_COLORS = {
    pet: { stroke: "#38bdf8", fill: "rgba(56, 189, 248, 0.42)", faint: "rgba(56, 189, 248, 0.14)", label: "PET" },
    can: { stroke: "#22c55e", fill: "rgba(34, 197, 94, 0.42)", faint: "rgba(34, 197, 94, 0.14)", label: "CAN" },
    other: { stroke: "#c084fc", fill: "rgba(192, 132, 252, 0.42)", faint: "rgba(192, 132, 252, 0.14)", label: "OTHER" },
  };
  const NOMINAL_H_M = { pet: 0.068, can: 0.105, other: 0.070 };
  const DEFAULT_DIMS_M = { pet: [0.068, 0.190], can: [0.066, 0.122], other: [0.076, 0.076] };
  const TABLE_Z_M = -0.0257;
  const BIN_Z_FLOOR_M = -0.39;

  function norm3(v) {
    const m = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / m, v[1] / m, v[2] / m];
  }
  function cross3(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }
  function dot3(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  function sub3(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }
  function add3(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  }
  function scale3(a, s) {
    return [a[0] * s, a[1] * s, a[2] * s];
  }

  function pointInPoly(px, py, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1];
      const xj = poly[j][0], yj = poly[j][1];
      const intersect = ((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-9) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function convexHull(pts) {
    if (pts.length <= 3) return pts;
    const sorted = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cross2 = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lower = [];
    for (const p of sorted) {
      while (lower.length >= 2 && cross2(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
      lower.push(p);
    }
    const upper = [];
    for (let i = sorted.length - 1; i >= 0; i--) {
      const p = sorted[i];
      while (upper.length >= 2 && cross2(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
      upper.push(p);
    }
    lower.pop();
    upper.pop();
    return lower.concat(upper);
  }

  function defaultBinCorners(gxyz, j1Deg, halfM = 0.125) {
    const az = ((j1Deg ?? 90) * Math.PI) / 180;
    const xAx = [-Math.sin(az), Math.cos(az), 0];
    const yAx = [Math.cos(az), Math.sin(az), 0];
    return [
      add3(gxyz, add3(scale3(xAx, -halfM), scale3(yAx, -halfM))),
      add3(gxyz, add3(scale3(xAx, halfM), scale3(yAx, -halfM))),
      add3(gxyz, add3(scale3(xAx, halfM), scale3(yAx, halfM))),
      add3(gxyz, add3(scale3(xAx, -halfM), scale3(yAx, halfM))),
    ];
  }

  function mouthCornersFromT(T, halfM = 0.125) {
    const o = [T[0][3], T[1][3], T[2][3]];
    const xAx = norm3([T[0][0], T[1][0], T[2][0]]);
    const yAx = norm3([T[0][1], T[1][1], T[2][1]]);
    let nAx = norm3([T[0][2], T[1][2], T[2][2]]);
    if (nAx[2] < 0) nAx = scale3(nAx, -1);
    const corners = [
      add3(o, add3(scale3(xAx, -halfM), scale3(yAx, -halfM))),
      add3(o, add3(scale3(xAx, halfM), scale3(yAx, -halfM))),
      add3(o, add3(scale3(xAx, halfM), scale3(yAx, halfM))),
      add3(o, add3(scale3(xAx, -halfM), scale3(yAx, halfM))),
    ];
    return { origin: o, normal: nAx, xAx, yAx, corners };
  }

  class Workspace3DView {
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.onHoverTrack = opts.onHoverTrack || (() => {});
      this.onSelectTrack = opts.onSelectTrack || (() => {});
      this.showArm = true;
      this.showJitter = true;
      this.activePreset = "iso";
      this.cam = { yaw: -0.92, pitch: 0.48, dist: 2.75, target: [0.18, 0.62, 0.02] };
      this.data = {
        detections: [],
        confThresh: 0.50,
        robot: null,
        bins: {},
        destBinCls: null,
        ballistics: null,
        selectedTrackId: null,
        hoverTrackId: null,
        tableViewReady: false,
      };
      this._pickItems = [];
      this._dirty = true;
      this._rafId = null;
      this._w = 0;
      this._h = 0;
      this._dpr = 1;
      this._pointers = new Map();
      this._dragState = null;
      this._lastPinch = null;
      this._bindEvents();
      this._observeResize();
      this.scheduleRender();
    }

    setData(patch) {
      Object.assign(this.data, patch);
      this.scheduleRender();
    }

    setOptions({ showArm, showJitter }) {
      if (typeof showArm === "boolean") this.showArm = showArm;
      if (typeof showJitter === "boolean") this.showJitter = showJitter;
      this.scheduleRender();
    }

    setPreset(name) {
      this.activePreset = name;
      const dist = this.data.ballistics;
      const destCls = this.data.destBinCls;
      const activeBin = destCls && this.data.bins ? this.data.bins[destCls] : null;
      if (name === "iso") {
        this.cam = { yaw: -0.92, pitch: 0.48, dist: 2.75, target: [0.18, 0.62, 0.02] };
      } else if (name === "top") {
        this.cam = { yaw: -Math.PI / 2, pitch: 1.48, dist: 3.10, target: [0.18, 0.58, 0.0] };
      } else if (name === "side") {
        this.cam = { yaw: 0.03, pitch: 0.14, dist: 2.80, target: [0.15, 0.68, 0.22] };
      } else if (name === "bin") {
        const g = (dist && Array.isArray(dist.g_xyz_m)) ? dist.g_xyz_m : (activeBin && activeBin.g_xyz_m);
        if (Array.isArray(g) && g.length === 3) {
          const az = Math.atan2(g[1], g[0]);
          this.cam = { yaw: az + Math.PI, pitch: 0.88, dist: 0.96, target: [g[0], g[1], g[2] + 0.02] };
        } else {
          this.cam = { yaw: -Math.PI / 2, pitch: 0.85, dist: 1.35, target: [0.10, 1.35, -0.35] };
        }
      }
      this.scheduleRender();
    }

    focusSelectedOrReset() {
      const selId = this.data.selectedTrackId;
      if (selId != null) {
        const d = (this.data.detections || []).find((x) => Number(x.track_id) === Number(selId));
        const xy = d && (d.mask_grasp_base_xy_mm || d.est_base_xy_mm);
        if (Array.isArray(xy) && xy.length === 2) {
          this.cam.target = [xy[0] / 1000, xy[1] / 1000, 0.05];
          this.cam.dist = Math.min(this.cam.dist, 1.15);
          this.scheduleRender();
          return;
        }
      }
      this.setPreset("iso");
    }

    scheduleRender() {
      this._dirty = true;
      if (this._rafId != null) return;
      this._rafId = window.requestAnimationFrame(() => {
        this._rafId = null;
        if (!document.hidden && this._dirty) this._render();
      });
    }

    _observeResize() {
      if (typeof ResizeObserver !== "undefined") {
        this._ro = new ResizeObserver(() => this.scheduleRender());
        this._ro.observe(this.canvas.parentElement || this.canvas);
      } else {
        window.addEventListener("resize", () => this.scheduleRender());
      }
    }

    _syncSize() {
      const parent = this.canvas.parentElement;
      if (!parent) return false;
      const rect = parent.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return false;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const nw = Math.round(rect.width);
      const nh = Math.round(rect.height);
      if (nw !== this._w || nh !== this._h || dpr !== this._dpr) {
        this._w = nw;
        this._h = nh;
        this._dpr = dpr;
        this.canvas.width = Math.round(nw * dpr);
        this.canvas.height = Math.round(nh * dpr);
        this.canvas.style.width = `${nw}px`;
        this.canvas.style.height = `${nh}px`;
      }
      return true;
    }

    _buildCamera() {
      const cp = Math.cos(this.cam.pitch), sp = Math.sin(this.cam.pitch);
      const cy = Math.cos(this.cam.yaw), sy = Math.sin(this.cam.yaw);
      const eye = [
        this.cam.target[0] + this.cam.dist * cp * cy,
        this.cam.target[1] + this.cam.dist * cp * sy,
        this.cam.target[2] + this.cam.dist * sp,
      ];
      const f = norm3(sub3(this.cam.target, eye));
      let r = cross3(f, [0, 0, 1]);
      if (Math.hypot(r[0], r[1], r[2]) < 1e-4) r = [1, 0, 0];
      else r = norm3(r);
      const u = norm3(cross3(r, f));
      const focal = Math.min(this._w, this._h) * 0.94;
      const cx0 = this._w * 0.5;
      const cy0 = this._h * 0.52;
      return {
        eye, f, r, u, focal, cx0, cy0,
        project: (p) => {
          const dp = sub3(p, eye);
          const cz = dot3(dp, f);
          if (cz <= 0.04) return null;
          const sx = cx0 + (dot3(dp, r) / cz) * focal;
          const sy = cy0 - (dot3(dp, u) / cz) * focal;
          return [sx, sy, cz];
        },
      };
    }

    _drawPoly3D(ctx, cam, pts, { stroke, fill, lineWidth = 1.5, dash = null } = {}) {
      const proj = [];
      for (const p of pts) {
        const s = cam.project(p);
        if (!s) return null;
        proj.push(s);
      }
      ctx.save();
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      proj.forEach((s, i) => (i === 0 ? ctx.moveTo(s[0], s[1]) : ctx.lineTo(s[0], s[1])));
      ctx.closePath();
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lineWidth;
        ctx.stroke();
      }
      ctx.restore();
      return proj;
    }

    _drawLine3D(ctx, cam, pts, { stroke = "#fff", lineWidth = 1.5, dash = null, alpha = 1.0 } = {}) {
      if (!pts || pts.length < 2) return;
      ctx.save();
      ctx.globalAlpha = alpha;
      if (dash) ctx.setLineDash(dash);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      let started = false;
      for (const p of pts) {
        const s = cam.project(p);
        if (!s) { started = false; continue; }
        if (!started) { ctx.moveTo(s[0], s[1]); started = true; }
        else ctx.lineTo(s[0], s[1]);
      }
      ctx.stroke();
      ctx.restore();
    }

    _drawLabel(ctx, sx, sy, text, color = "#e2e8f0") {
      ctx.save();
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      const w = ctx.measureText(text).width + 10;
      ctx.fillStyle = "rgba(10, 14, 20, 0.84)";
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1;
      const x = Math.round(sx - w * 0.5);
      const y = Math.round(sy - 19);
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(x, y, w, 17, 4);
      else ctx.rect(x, y, w, 17);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(text, sx, y + 8.5);
      ctx.restore();
    }

    _render() {
      this._dirty = false;
      if (!this._syncSize()) return;
      const ctx = this.ctx;
      const w = this._w, h = this._h;
      ctx.save();
      ctx.setTransform(this._dpr, 0, 0, this._dpr, 0, 0);

      // Background gradient
      const bg = ctx.createLinearGradient(0, 0, 0, h);
      bg.addColorStop(0, "#0b1017");
      bg.addColorStop(1, "#0f151f");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const cam = this._buildCamera();

      // Floor reference grid around bins (z = -0.39 m)
      for (let gx = -1.6; gx <= 1.61; gx += 0.4) {
        this._drawLine3D(ctx, cam, [[gx, -0.4, BIN_Z_FLOOR_M], [gx, 2.0, BIN_Z_FLOOR_M]], {
          stroke: "rgba(148, 163, 184, 0.08)", lineWidth: 1,
        });
      }
      for (let gy = -0.4; gy <= 2.01; gy += 0.4) {
        this._drawLine3D(ctx, cam, [[-1.6, gy, BIN_Z_FLOOR_M], [1.6, gy, BIN_Z_FLOOR_M]], {
          stroke: "rgba(148, 163, 184, 0.08)", lineWidth: 1,
        });
      }

      // Throw sector wedge (J1 40..140 deg, R 0.32..1.85 m)
      const wedgePts = [];
      for (let deg = 40; deg <= 140; deg += 5) {
        const a = (deg * Math.PI) / 180;
        wedgePts.push([1.85 * Math.cos(a), 1.85 * Math.sin(a), TABLE_Z_M - 0.004]);
      }
      for (let deg = 140; deg >= 40; deg -= 10) {
        const a = (deg * Math.PI) / 180;
        wedgePts.push([0.32 * Math.cos(a), 0.32 * Math.sin(a), TABLE_Z_M - 0.004]);
      }
      this._drawPoly3D(ctx, cam, wedgePts, {
        fill: "rgba(59, 130, 246, 0.055)",
        stroke: "rgba(59, 130, 246, 0.24)",
        lineWidth: 1,
        dash: [5, 5],
      });

      // Workbench tabletop + safe grasp zone
      this._drawPoly3D(ctx, cam, [
        [0.12, -0.34, TABLE_Z_M], [0.68, -0.34, TABLE_Z_M],
        [0.68, 0.36, TABLE_Z_M], [0.12, 0.36, TABLE_Z_M],
      ], { fill: "rgba(30, 41, 59, 0.65)", stroke: "rgba(148, 163, 184, 0.38)", lineWidth: 1.2 });

      this._drawPoly3D(ctx, cam, [
        [0.24, -0.22, TABLE_Z_M + 0.002], [0.56, -0.22, TABLE_Z_M + 0.002],
        [0.56, 0.27, TABLE_Z_M + 0.002], [0.24, 0.27, TABLE_Z_M + 0.002],
      ], { fill: "rgba(34, 197, 94, 0.09)", stroke: "rgba(34, 197, 94, 0.50)", lineWidth: 1.2, dash: [4, 4] });

      // Base axes
      this._drawLine3D(ctx, cam, [[0, 0, 0], [0.20, 0, 0]], { stroke: "#f87171", lineWidth: 2 });
      this._drawLine3D(ctx, cam, [[0, 0, 0], [0, 0.20, 0]], { stroke: "#4ade80", lineWidth: 2 });
      this._drawLine3D(ctx, cam, [[0, 0, 0], [0, 0, 0.20]], { stroke: "#60a5fa", lineWidth: 2 });
      const axLblX = cam.project([0.23, 0, 0]);
      const axLblY = cam.project([0, 0.23, 0]);
      if (axLblX) { ctx.fillStyle = "#fca5a5"; ctx.font = "700 10px monospace"; ctx.fillText("X", axLblX[0], axLblX[1]); }
      if (axLblY) { ctx.fillStyle = "#86efac"; ctx.font = "700 10px monospace"; ctx.fillText("Y", axLblY[0], axLblY[1]); }

      // Collect depth-sorted bins and trash items
      const drawables = [];
      const bins = this.data.bins || {};
      const destCls = this.data.destBinCls;
      for (const bcls of ["pet", "can", "other"]) {
        const bi = bins[bcls];
        if (!bi || !bi.scan_ready || !Array.isArray(bi.g_xyz_m) || bi.g_xyz_m.length !== 3) continue;
        const pCenter = cam.project(bi.g_xyz_m);
        drawables.push({
          depth: pCenter ? pCenter[2] : 99,
          draw: () => this._drawBin(ctx, cam, bcls, bi, bcls === destCls),
        });
      }

      // Discovered tabletop trash items
      this._pickItems = [];
      const dets = (this.data.detections || []).filter((d) => {
        const confOk = Number(d.conf) >= Number(this.data.confThresh ?? 0.5);
        const selOk = this.data.selectedTrackId != null && Number(d.track_id) === Number(this.data.selectedTrackId);
        return (confOk || selOk) && (Array.isArray(d.mask_grasp_base_xy_mm) || Array.isArray(d.est_base_xy_mm));
      });
      for (const d of dets) {
        const xyMm = Array.isArray(d.mask_grasp_base_xy_mm) ? d.mask_grasp_base_xy_mm : d.est_base_xy_mm;
        const cx = xyMm[0] / 1000, cy = xyMm[1] / 1000;
        const pC = cam.project([cx, cy, TABLE_Z_M + 0.04]);
        drawables.push({
          depth: pC ? pC[2] : 50,
          draw: () => this._drawTrashItem(ctx, cam, d, cx, cy),
        });
      }

      // Robot arm links
      if (this.showArm && this.data.robot && Array.isArray(this.data.robot.fk_joint_points_mm)) {
        const pts = this.data.robot.fk_joint_points_mm.map((p) => [p[0] / 1000, p[1] / 1000, p[2] / 1000]);
        const pMid = pts[3] ? cam.project(pts[3]) : null;
        drawables.push({
          depth: pMid ? pMid[2] : 20,
          draw: () => this._drawRobot(ctx, cam, pts),
        });
      }

      drawables.sort((a, b) => b.depth - a.depth);
      for (const item of drawables) item.draw();

      // Ballistic probability fan & mouth-plane cloud drawn on top for readability
      const dist = this.data.ballistics;
      if (dist && dist.feasible) this._drawBallistics(ctx, cam, dist);

      // 1D radial density strip inset (bottom-right)
      if (dist && dist.feasible && dist.radial_density) {
        this._drawRadialInset(ctx, dist.radial_density, w, h);
      }

      ctx.restore();
    }

    _drawBin(ctx, cam, bcls, bi, isActiveDest) {
      const style = CLASS_COLORS[bcls] || CLASS_COLORS.other;
      const inSector = Boolean(bi.in_throw_sector);
      const isStageA = Boolean(bi.stage_a_ready);
      const isStale = Boolean(bi.stale_stage_a);
      const g = bi.g_xyz_m;
      const geo = Array.isArray(bi.T_base_mouth) && bi.T_base_mouth.length === 4
        ? mouthCornersFromT(bi.T_base_mouth, 0.125)
        : { origin: g, normal: [0, 0, 1], corners: defaultBinCorners(g, bi.j1_throw_deg, 0.125) };

      const rim = geo.corners;
      const down = scale3(geo.normal, -0.34);
      const base = rim.map((c) => add3(c, down));

      const strokeCol = !inSector ? "#94a3b8" : (isStale ? "#eab308" : style.stroke);
      const fillCol = !inSector ? "rgba(100,116,139,0.12)" : (isStageA ? style.faint : "rgba(15,23,42,0.22)");
      const dash = !inSector ? [5, 4] : null;

      // Walls
      for (let i = 0; i < 4; i++) {
        const j = (i + 1) % 4;
        this._drawPoly3D(ctx, cam, [rim[i], rim[j], base[j], base[i]], {
          fill: fillCol,
          stroke: strokeCol,
          lineWidth: isActiveDest ? 1.4 : 0.9,
          dash,
        });
      }
      // Mouth rim
      this._drawPoly3D(ctx, cam, rim, {
        fill: isActiveDest ? "rgba(255,255,255,0.06)" : "rgba(15,23,42,0.16)",
        stroke: strokeCol,
        lineWidth: isActiveDest ? 2.6 : 1.5,
        dash,
      });

      const lblP = cam.project(add3(geo.origin, [0, 0, 0.08]));
      if (lblP) {
        const stTag = !inSector ? "섹터밖" : (isStageA ? "보정완료" : (isStale ? "재보정" : "스캔만"));
        this._drawLabel(ctx, lblP[0], lblP[1], `${style.label} #${bi.tag_id ?? ""} · ${stTag}`, strokeCol);
      }
    }

    _drawTrashItem(ctx, cam, d, cx, cy) {
      const cls = String(d.cls_name || "other").toLowerCase();
      const style = CLASS_COLORS[cls] || CLASS_COLORS.other;
      const inZone = Boolean(d.in_grasp_zone);
      const diagOnly = Boolean(d.diagnostic_only);
      const isSel = this.data.selectedTrackId != null && Number(d.track_id) === Number(this.data.selectedTrackId);
      const isHover = this.data.hoverTrackId != null && Number(d.track_id) === Number(this.data.hoverTrackId);

      const pp = d.physical_prior && d.physical_prior.valid ? d.physical_prior : null;
      const defDims = DEFAULT_DIMS_M[cls] || DEFAULT_DIMS_M.other;
      const wM = (d.mask_w_vis_mm ? Number(d.mask_w_vis_mm) / 1000 : null) || (pp?.dims_mm?.D ? Number(pp.dims_mm.D) / 1000 : defDims[0]);
      const lM = (d.mask_major_len_mm ? Number(d.mask_major_len_mm) / 1000 : null) || (pp?.dims_mm?.L ? Number(pp.dims_mm.L) / 1000 : defDims[1]);
      const hM = (pp?.dims_mm?.H ? Number(pp.dims_mm.H) / 1000 : null) || NOMINAL_H_M[cls] || 0.07;
      const yaw = Number.isFinite(Number(d.mask_yaw_rad)) ? Number(d.mask_yaw_rad) : 0;

      const hw = Math.max(0.022, Math.min(0.09, wM * 0.5));
      const hl = Math.max(0.024, Math.min(0.14, lM * 0.5));
      const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
      const localCorners = [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]];
      const bot = localCorners.map(([lx, ly]) => [cx + lx * cosY - ly * sinY, cy + lx * sinY + ly * cosY, TABLE_Z_M + 0.002]);
      const top = bot.map((p) => [p[0], p[1], p[2] + hM]);

      const fill = diagOnly ? "rgba(148,163,184,0.12)" : (inZone ? style.fill : style.faint);
      const stroke = isSel ? "#ffffff" : (isHover ? "#22d3ee" : (inZone ? style.stroke : "#fb923c"));
      const dash = inZone ? null : [4, 3];
      const lw = isSel ? 2.4 : (isHover ? 2.0 : 1.2);

      const screenPts = [];
      for (let i = 0; i < 4; i++) {
        const j = (i + 1) % 4;
        const pFace = this._drawPoly3D(ctx, cam, [bot[i], bot[j], top[j], top[i]], { fill, stroke, lineWidth: lw, dash });
        if (pFace) screenPts.push(...pFace.map((s) => [s[0], s[1]]));
      }
      const pTop = this._drawPoly3D(ctx, cam, top, { fill, stroke, lineWidth: lw, dash });
      if (pTop) screenPts.push(...pTop.map((s) => [s[0], s[1]]));

      // Register pickable hull
      if (screenPts.length >= 3 && d.track_id != null) {
        this._pickItems.push({
          trackId: Number(d.track_id),
          poly: convexHull(screenPts),
          depth: pTop ? pTop[0][2] : 99,
        });
      }

      if (isSel || isHover) {
        // Highlight ring on tabletop
        const ringPts = [];
        const rad = Math.max(hw, hl) + 0.025;
        for (let a = 0; a <= Math.PI * 2 + 0.01; a += Math.PI / 8) {
          ringPts.push([cx + Math.cos(a) * rad, cy + Math.sin(a) * rad, TABLE_Z_M + 0.004]);
        }
        this._drawLine3D(ctx, cam, ringPts, { stroke: isSel ? "#22d3ee" : "#e2e8f0", lineWidth: isSel ? 2.2 : 1.4 });
        const topCenter = [cx, cy, TABLE_Z_M + hM];
        const lblAnchor = [cx, cy, TABLE_Z_M + hM + 0.14];
        this._drawLine3D(ctx, cam, [topCenter, lblAnchor], { stroke: "#e2e8f0", lineWidth: 1, dash: [2, 2] });
        const sp = cam.project(lblAnchor);
        if (sp) {
          const massTxt = pp && pp.mass_est_g ? ` ${Number(pp.mass_est_g).toFixed(0)}g` : "";
          this._drawLabel(ctx, sp[0], sp[1], `${style.label} ${(Number(d.conf) * 100).toFixed(0)}%${massTxt}`, "#ffffff");
        }
      }
    }

    _drawRobot(ctx, cam, pts) {
      // Pedestal ring
      const baseRing = [];
      for (let a = 0; a <= Math.PI * 2 + 0.01; a += Math.PI / 8) {
        baseRing.push([Math.cos(a) * 0.085, Math.sin(a) * 0.085, TABLE_Z_M + 0.005]);
      }
      this._drawPoly3D(ctx, cam, baseRing, { fill: "rgba(100,116,139,0.5)", stroke: "#94a3b8", lineWidth: 1.5 });
      this._drawLine3D(ctx, cam, pts.slice(0, 6), { stroke: "#94a3b8", lineWidth: 8, alpha: 0.35 });
      this._drawLine3D(ctx, cam, pts.slice(0, 6), { stroke: "#cbd5e1", lineWidth: 3.5 });
      if (pts.length >= 7) {
        this._drawLine3D(ctx, cam, [pts[5], pts[6]], { stroke: "#38bdf8", lineWidth: 3.0 });
      }
      for (let i = 0; i < pts.length; i++) {
        const s = cam.project(pts[i]);
        if (!s) continue;
        ctx.beginPath();
        ctx.arc(s[0], s[1], i === pts.length - 1 ? 4.5 : 3.5, 0, Math.PI * 2);
        ctx.fillStyle = i === pts.length - 1 ? "#38bdf8" : "#f8fafc";
        ctx.fill();
      }
    }

    _drawBallistics(ctx, cam, dist) {
      // Effective aperture square inside bin mouth
      if (Array.isArray(dist.eff_mouth_corners_3d) && dist.eff_mouth_corners_3d.length === 4) {
        this._drawPoly3D(ctx, cam, dist.eff_mouth_corners_3d, {
          stroke: "#86efac",
          lineWidth: 1.4,
          dash: [4, 3],
        });
      }

      // Faint MC sample arcs when jitter enabled
      if (this.showJitter && Array.isArray(dist.mc_sample_trajectories)) {
        for (const tr of dist.mc_sample_trajectories) {
          this._drawLine3D(ctx, cam, tr, { stroke: "#93c5fd", lineWidth: 0.9, alpha: 0.16 });
        }
      }

      // Quadrature drag fan (alpha proportional to posterior weight)
      if (Array.isArray(dist.quad_trajectories)) {
        let maxW = 0.01;
        for (const qt of dist.quad_trajectories) maxW = Math.max(maxW, Number(qt.weight || 0));
        for (const qt of dist.quad_trajectories) {
          const wNorm = Math.max(0.18, Math.min(1.0, Number(qt.weight || 0) / maxW));
          this._drawLine3D(ctx, cam, qt.points, {
            stroke: qt.in_mouth ? "#22c55e" : "#ef4444",
            lineWidth: 1.0 + wNorm * 1.4,
            alpha: 0.18 + wNorm * 0.52,
          });
        }
      }

      // k_lo / k_hi dashed bounds
      if (Array.isArray(dist.k_lo_trajectory)) {
        this._drawLine3D(ctx, cam, dist.k_lo_trajectory, { stroke: "#fbbf24", lineWidth: 1.3, dash: [5, 4], alpha: 0.75 });
      }
      if (Array.isArray(dist.k_hi_trajectory)) {
        this._drawLine3D(ctx, cam, dist.k_hi_trajectory, { stroke: "#fb7185", lineWidth: 1.3, dash: [5, 4], alpha: 0.75 });
      }

      // Nominal bold curve
      if (Array.isArray(dist.nominal_trajectory)) {
        this._drawLine3D(ctx, cam, dist.nominal_trajectory, {
          stroke: dist.nominal_in_mouth ? "#ffffff" : "#fca5a5",
          lineWidth: 2.6,
        });
      }

      // Release point diamond
      if (Array.isArray(dist.rel_point_3d)) {
        const sr = cam.project(dist.rel_point_3d);
        if (sr) {
          ctx.save();
          ctx.fillStyle = "#38bdf8";
          ctx.strokeStyle = "#0f172a";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(sr[0], sr[1] - 6);
          ctx.lineTo(sr[0] + 6, sr[1]);
          ctx.lineTo(sr[0], sr[1] + 6);
          ctx.lineTo(sr[0] - 6, sr[1]);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        }
      }

      // 1-sigma & 2-sigma landing ellipses
      if (this.showJitter) {
        if (Array.isArray(dist.ellipse_2sigma_3d) && dist.ellipse_2sigma_3d.length > 2) {
          this._drawLine3D(ctx, cam, dist.ellipse_2sigma_3d, { stroke: "#facc15", lineWidth: 1.5, dash: [4, 3], alpha: 0.9 });
        }
        if (Array.isArray(dist.ellipse_1sigma_3d) && dist.ellipse_1sigma_3d.length > 2) {
          this._drawLine3D(ctx, cam, dist.ellipse_1sigma_3d, { stroke: "#22d3ee", lineWidth: 2.0, alpha: 0.95 });
        }
        if (Array.isArray(dist.landing_points_3d)) {
          for (const pt of dist.landing_points_3d) {
            const s = cam.project([pt[0], pt[1], pt[2]]);
            if (!s) continue;
            ctx.beginPath();
            ctx.arc(s[0], s[1], 2.4, 0, Math.PI * 2);
            ctx.fillStyle = pt[3] ? "rgba(74, 222, 128, 0.85)" : "rgba(248, 113, 113, 0.82)";
            ctx.fill();
          }
        }
      }

      // Nominal landing cross
      if (Array.isArray(dist.nominal_landing_3d)) {
        const sn = cam.project(dist.nominal_landing_3d);
        if (sn) {
          ctx.save();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(sn[0] - 6, sn[1]); ctx.lineTo(sn[0] + 6, sn[1]);
          ctx.moveTo(sn[0], sn[1] - 6); ctx.lineTo(sn[0], sn[1] + 6);
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    _drawRadialInset(ctx, rd, w, h) {
      if (w < 300 || !Array.isArray(rd.r_offsets_mm) || !Array.isArray(rd.pdf)) return;
      const bw = Math.min(220, w - 24);
      const bh = 64;
      const bx = w - bw - 10;
      const by = h - bh - 10;
      const padL = 10, padR = 10, padT = 18, padB = 18;
      const pw = bw - padL - padR;
      const ph = bh - padT - padB;
      const xMin = -260, xMax = 260;
      const mapX = (mm) => bx + padL + ((mm - xMin) / (xMax - xMin)) * pw;

      ctx.save();
      ctx.fillStyle = "rgba(10, 14, 20, 0.82)";
      ctx.strokeStyle = "rgba(148, 163, 184, 0.32)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, 7);
      else ctx.rect(bx, by, bw, bh);
      ctx.fill();
      ctx.stroke();

      // Effective mouth band
      const effH = Number(rd.eff_half_mm || 90);
      const mH = Number(rd.mouth_half_mm || 125);
      ctx.fillStyle = "rgba(34, 197, 94, 0.16)";
      ctx.fillRect(mapX(-effH), by + padT, mapX(effH) - mapX(-effH), ph);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.5)";
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(mapX(-mH), by + padT); ctx.lineTo(mapX(-mH), by + padT + ph);
      ctx.moveTo(mapX(mH), by + padT); ctx.lineTo(mapX(mH), by + padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      // Density curve
      ctx.beginPath();
      rd.r_offsets_mm.forEach((mm, idx) => {
        const x = mapX(mm);
        const y = by + padT + ph * (1 - Number(rd.pdf[idx] || 0));
        if (idx === 0) ctx.moveTo(x, by + padT + ph);
        ctx.lineTo(x, y);
      });
      ctx.lineTo(mapX(rd.r_offsets_mm[rd.r_offsets_mm.length - 1]), by + padT + ph);
      ctx.closePath();
      ctx.fillStyle = "rgba(56, 189, 248, 0.32)";
      ctx.fill();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // lo / nom / hi ticks
      for (const [val, col] of [[rd.r_lo_err_mm, "#fbbf24"], [rd.r_nom_err_mm, "#ffffff"], [rd.r_hi_err_mm, "#fb7185"]]) {
        if (val == null) continue;
        const tx = Math.max(bx + padL, Math.min(bx + padL + pw, mapX(val)));
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(tx, by + padT + ph - 5);
        ctx.lineTo(tx, by + padT + ph + 3);
        ctx.stroke();
      }

      ctx.fillStyle = "#cbd5e1";
      ctx.font = "600 9.5px ui-monospace, Menlo, monospace";
      ctx.fillText("반경 착탄 밀도 (mm)", bx + padL, by + 11);
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`-${Math.round(mH)}`, mapX(-mH) - 12, by + bh - 5);
      ctx.fillText("0", mapX(0) - 3, by + bh - 5);
      ctx.fillText(`+${Math.round(mH)}`, mapX(mH) - 12, by + bh - 5);
      ctx.restore();
    }

    _pickAt(clientX, clientY) {
      const rect = this.canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      const hits = this._pickItems.filter((it) => pointInPoly(x, y, it.poly));
      if (!hits.length) return null;
      hits.sort((a, b) => a.depth - b.depth);
      return hits[0].trackId;
    }

    _bindEvents() {
      const c = this.canvas;
      c.addEventListener("contextmenu", (ev) => ev.preventDefault());
      c.addEventListener("dblclick", () => this.focusSelectedOrReset());

      c.addEventListener("wheel", (ev) => {
        ev.preventDefault();
        const factor = ev.deltaY > 0 ? 1.09 : 0.92;
        this.cam.dist = Math.max(0.55, Math.min(6.0, this.cam.dist * factor));
        this.scheduleRender();
      }, { passive: false });

      c.addEventListener("pointerdown", (ev) => {
        this._pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY, button: ev.button, shift: ev.shiftKey });
        if (this._pointers.size === 1) {
          this._dragState = {
            startX: ev.clientX,
            startY: ev.clientY,
            lastX: ev.clientX,
            lastY: ev.clientY,
            moved: false,
            pan: ev.button === 2 || ev.shiftKey,
            pointerType: ev.pointerType,
          };
          if (ev.pointerType !== "touch") c.setPointerCapture(ev.pointerId);
        } else if (this._pointers.size === 2) {
          const pts = Array.from(this._pointers.values());
          this._lastPinch = {
            dist: Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y),
            mx: 0.5 * (pts[0].x + pts[1].x),
            my: 0.5 * (pts[0].y + pts[1].y),
          };
          if (this._dragState) this._dragState.moved = true;
        }
      });

      c.addEventListener("pointermove", (ev) => {
        if (!this._pointers.has(ev.pointerId)) {
          if (ev.pointerType === "mouse") {
            const tid = this._pickAt(ev.clientX, ev.clientY);
            if (tid !== this.data.hoverTrackId) this.onHoverTrack(tid);
            c.style.cursor = tid != null ? "pointer" : "grab";
          }
          return;
        }
        this._pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY, button: ev.button, shift: ev.shiftKey });

        if (this._pointers.size === 2) {
          const pts = Array.from(this._pointers.values());
          const d = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
          const mx = 0.5 * (pts[0].x + pts[1].x);
          const my = 0.5 * (pts[0].y + pts[1].y);
          if (this._lastPinch && this._lastPinch.dist > 10) {
            this.cam.dist = Math.max(0.55, Math.min(6.0, this.cam.dist * (this._lastPinch.dist / Math.max(10, d))));
            this.cam.yaw -= (mx - this._lastPinch.mx) * 0.008;
            this.cam.pitch = Math.max(0.05, Math.min(1.52, this.cam.pitch + (my - this._lastPinch.my) * 0.008));
            this.scheduleRender();
          }
          this._lastPinch = { dist: d, mx, my };
          return;
        }

        const st = this._dragState;
        if (!st) return;
        const dx = ev.clientX - st.lastX;
        const dy = ev.clientY - st.lastY;
        st.lastX = ev.clientX;
        st.lastY = ev.clientY;
        if (Math.hypot(ev.clientX - st.startX, ev.clientY - st.startY) > 6) st.moved = true;
        if (st.pointerType === "touch") return; // Leave 1-finger touch drag to page scroll (pan-y).
        if (st.pan) {
          const cam = this._buildCamera();
          const sc = this.cam.dist * 0.0018;
          this.cam.target = add3(this.cam.target, add3(scale3(cam.r, -dx * sc), scale3(cam.u, dy * sc)));
        } else {
          this.cam.yaw -= dx * 0.0075;
          this.cam.pitch = Math.max(0.05, Math.min(1.52, this.cam.pitch + dy * 0.0075));
        }
        this.scheduleRender();
      });

      const endPtr = (ev) => {
        const st = this._dragState;
        const wasSingle = this._pointers.size === 1;
        this._pointers.delete(ev.pointerId);
        if (this._pointers.size < 2) this._lastPinch = null;
        if (wasSingle && st && !st.moved && ev.type === "pointerup") {
          const tid = this._pickAt(ev.clientX, ev.clientY);
          if (tid != null) this.onSelectTrack(tid);
        }
        if (this._pointers.size === 0) this._dragState = null;
      };
      c.addEventListener("pointerup", endPtr);
      c.addEventListener("pointercancel", endPtr);
      c.addEventListener("pointerleave", () => {
        if (this.data.hoverTrackId != null) this.onHoverTrack(null);
      });
    }
  }

  window.Workspace3DView = Workspace3DView;
})();
