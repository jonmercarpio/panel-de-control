import { getGamePowerOwner, updateGameSteamSetting, type GamePowerOwnerState } from "../api";
import { readRunningGame } from "../tdp/runningGame";
import { createPerformanceSettingsDeps } from "./performanceSettingsRuntime";
import { readPerformanceSettings, steamFpsCapValue, writePerformanceSetting } from "./performanceSettings";
import { readSteamPerformanceProfile, resolveSteamPerformanceStore, syncSteamPerformanceProfile } from "./performanceRuntime";
import { recordSteamPerformanceDiagnostic } from "./performanceDiagnostics";
import { readString, writeString } from "../system/pdcStorage";

let transaction: Promise<unknown> = Promise.resolve();
export function runSteamPerformanceTransaction<T>(operation: () => Promise<T>): Promise<T> {
  const next = transaction.then(operation, operation);
  transaction = next.catch(() => undefined);
  return next;
}

interface PowerSettingsStore {
  GetClientSetting: (name: string) => [unknown, (value: number | boolean) => unknown];
}

async function reapplyPowerSettings(stableAppid: string | null, liveAppid: number | null, alive: () => boolean): Promise<boolean> {
  const sameContext = () => {
    const current = readRunningGame();
    return alive() && (current?.appid ?? null) === stableAppid && (current?.liveAppid ?? null) === liveAppid;
  };
  if (!sameContext()) return false;
  const state = await getGamePowerOwner();
  if (!sameContext() || state.context_appid !== stableAppid || state.owner !== "steam"
    || state.supported !== true) return false;
  const capabilities = createPerformanceSettingsDeps().steamOs() as Record<string, unknown> | null;
  const store = (globalThis as unknown as { window?: { settingsStore?: PowerSettingsStore } }).window?.settingsStore;
  if (!capabilities || typeof store?.GetClientSetting !== "function") return false;
  let requested = false;
  for (const [capability, valueKey, enabledKey] of [
    ["is_tdp_limit_available", "steamos_tdp_limit", "steamos_tdp_limit_enabled"],
    ["is_manual_gpu_clock_available", "steamos_manual_gpu_clock_hz", "steamos_manual_gpu_clock_enabled"],
  ]) {
    if (!sameContext()) return requested;
    if (capabilities[capability] !== true) continue;
    const [enabled, setEnabled] = store.GetClientSetting(enabledKey);
    const [value, setValue] = store.GetClientSetting(valueKey);
    if (typeof enabled !== "boolean" || typeof setEnabled !== "function") continue;
    const validValue = typeof value === "number" && Number.isFinite(value) && Number.isInteger(value) && value > 0;
    if (enabled && (!validValue || typeof setValue !== "function")) continue;
    if (validValue && typeof setValue === "function") {
      if (!sameContext()) return requested;
      await setValue(value);
      requested = true;
    }
    if (!sameContext()) return requested;
    await setEnabled(enabled);
    requested = true;
  }
  if (requested) recordSteamPerformanceDiagnostic("control", { status: "steam_power_reapply_requested" });
  return requested;
}

export async function reapplyResetPowerSettings(stableAppid: string | null, liveAppid: number | null, isCurrent: () => boolean): Promise<boolean> {
  const sameContext = () => {
    const current = readRunningGame();
    return isCurrent() && (current?.appid ?? null) === stableAppid && (current?.liveAppid ?? null) === liveAppid;
  };
  if (!sameContext()) return false;
  const state = await getGamePowerOwner();
  if (!sameContext() || state.context_appid !== stableAppid || !state.reset_pending || state.supported !== true) return false;
  const capabilities = createPerformanceSettingsDeps().steamOs() as Record<string, unknown> | null;
  const store = (globalThis as unknown as { window?: { settingsStore?: PowerSettingsStore } }).window?.settingsStore;
  if (!capabilities || typeof store?.GetClientSetting !== "function") return false;
  const setters: Array<(value: boolean) => unknown> = [];
  for (const [capability, key] of [
    ["is_tdp_limit_available", "steamos_tdp_limit_enabled"],
    ["is_manual_gpu_clock_available", "steamos_manual_gpu_clock_enabled"],
  ]) {
    if (typeof capabilities[capability] !== "boolean") return false;
    if (capabilities[capability] === false) continue;
    const [enabled, setEnabled] = store.GetClientSetting(key);
    if (typeof enabled !== "boolean" || typeof setEnabled !== "function") return false;
    setters.push(setEnabled);
  }
  if (!setters.length) return false;
  for (const setEnabled of setters) {
    if (!sameContext()) return false;
    await setEnabled(false);
  }
  if (!sameContext()) return false;
  recordSteamPerformanceDiagnostic("control", { status: "steam_power_reset_requested" });
  return true;
}

export async function reapplySteamPowerSettings(stableAppid: string, liveAppid: number): Promise<boolean> {
  try { return await reapplyPowerSettings(stableAppid, liveAppid, () => true); }
  catch { recordSteamPerformanceDiagnostic("control", { status: "steam_power_reapply_failed" }); return false; }
}

interface AutoFpsCapResult {
  state: GamePowerOwnerState;
  written: Set<string>;
  profileRequested: boolean;
}

interface AutoFpsRestoreEntry {
  appid: string;
  liveAppid: number;
  mode: "direct" | "controls";
  frameRateId: "appFrameRate" | "legacyFrameRate" | null;
  profileWasGlobal: boolean;
  previousFps: number;
  previousEnable: boolean | null;
  previousDisable: boolean | null;
  ownershipPrevious: Record<string, number | boolean>;
}

const AUTO_FPS_RESTORE_KEY = "pdc:autoTdpSteamFpsRestore";
const AUTO_FPS_RESTORE_LIMIT = 24;

function readRestoreMap(): Record<string, AutoFpsRestoreEntry> {
  try {
    const raw = readString(AUTO_FPS_RESTORE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? parsed as Record<string, AutoFpsRestoreEntry>
      : {};
  } catch {
    return {};
  }
}

function writeRestoreMap(map: Record<string, AutoFpsRestoreEntry>): void {
  const keys = Object.keys(map);
  while (keys.length > AUTO_FPS_RESTORE_LIMIT) {
    const oldest = keys.shift();
    if (oldest) delete map[oldest];
  }
  try {
    writeString(AUTO_FPS_RESTORE_KEY, JSON.stringify(map));
  } catch {}
}

function captureAutoFpsRestore(
  requirements: ReturnType<typeof createPerformanceSettingsDeps>,
  game: { appid: string; liveAppid: number },
  state: GamePowerOwnerState,
  profile: "game" | "global",
): AutoFpsRestoreEntry | null {
  const map = readRestoreMap();
  const existing = map[game.appid];
  if (existing) {
    if (existing.liveAppid !== game.liveAppid) {
      existing.liveAppid = game.liveAppid;
      writeRestoreMap(map);
    }
    return existing;
  }
  const controls = readPerformanceSettings(requirements);
  const frameRate = controls.find((control) => control.id === "appFrameRate" || control.id === "legacyFrameRate");
  let entry: AutoFpsRestoreEntry | null = null;
  if (frameRate?.kind === "options") {
    const disable = controls.find((control) => control.id === "disableFrameLimit");
    entry = {
      appid: game.appid,
      liveAppid: game.liveAppid,
      mode: "controls",
      frameRateId: frameRate.id as "appFrameRate" | "legacyFrameRate",
      profileWasGlobal: profile === "global",
      previousFps: frameRate.value,
      previousEnable: null,
      previousDisable: disable?.kind === "toggle" ? disable.value : null,
      ownershipPrevious: {},
    };
  } else if (requirements.settings) {
    try {
      const enable = requirements.settings.get("gamescope_enable_app_target_framerate");
      const disable = requirements.settings.get("gamescope_disable_framelimit");
      const current = requirements.settings.get("gamescope_app_target_framerate");
      if (typeof enable === "boolean" && typeof disable === "boolean"
        && typeof current === "number" && Number.isFinite(current)) {
        entry = {
          appid: game.appid,
          liveAppid: game.liveAppid,
          mode: "direct",
          frameRateId: "appFrameRate",
          profileWasGlobal: profile === "global",
          previousFps: current,
          previousEnable: enable,
          previousDisable: disable,
          ownershipPrevious: {},
        };
      }
    } catch {
      entry = null;
    }
  }
  if (!entry) return null;
  if (state.supported === true && state.explicit_owner === "pdc") {
    const previousAppFrameRate = state.steam_settings?.appFrameRate;
    if (typeof previousAppFrameRate === "number" && Number.isFinite(previousAppFrameRate)) {
      entry.ownershipPrevious.appFrameRate = previousAppFrameRate;
    }
    const previousDisable = state.steam_settings?.disableFrameLimit;
    if (typeof previousDisable === "boolean") {
      entry.ownershipPrevious.disableFrameLimit = previousDisable;
    }
  }
  map[game.appid] = entry;
  writeRestoreMap(map);
  return entry;
}

async function restoreAutoFpsCap(
  requirements: ReturnType<typeof createPerformanceSettingsDeps>,
  game: { appid: string; liveAppid: number },
  state: GamePowerOwnerState,
  sameContext: () => boolean,
): Promise<{ state: GamePowerOwnerState; restored: boolean }> {
  const map = readRestoreMap();
  const entry = map[game.appid];
  if (!entry) return { state, restored: false };
  if (state.supported === true && state.explicit_owner !== "pdc") return { state, restored: false };
  const profile = readSteamPerformanceProfile(game.liveAppid);
  if (profile === "unknown") return { state, restored: false };
  if (profile === "global") {
    if (!entry.profileWasGlobal) return { state, restored: false };
    delete map[game.appid];
    writeRestoreMap(map);
    recordSteamPerformanceDiagnostic("control", { status: "auto_fps_restored" });
    return { state, restored: true };
  }
  if (profile !== "game") return { state, restored: false };
  let next = state;
  let ok = true;
  const context = { scope: "game" as const, runningGameId: game.liveAppid };
  if (entry.mode === "direct" && requirements.settings) {
    try {
      const enable = requirements.settings.get("gamescope_enable_app_target_framerate");
      const disable = requirements.settings.get("gamescope_disable_framelimit");
      const current = requirements.settings.get("gamescope_app_target_framerate");
      if (!sameContext()) return { state: next, restored: false };
      if (entry.previousEnable !== null && enable !== entry.previousEnable) {
        requirements.settings.set("gamescope_enable_app_target_framerate", entry.previousEnable);
      }
      if (entry.previousDisable !== null && disable !== entry.previousDisable) {
        requirements.settings.set("gamescope_disable_framelimit", entry.previousDisable);
      }
      if (current !== entry.previousFps) {
        requirements.settings.set("gamescope_app_target_framerate", entry.previousFps);
      }
      if (!sameContext()) return { state: next, restored: false };
    } catch {
      ok = false;
    }
  } else if (entry.mode === "controls" && entry.frameRateId) {
    if (!sameContext()) return { state: next, restored: false };
    const controls = readPerformanceSettings(requirements);
    const disable = controls.find((control) => control.id === "disableFrameLimit");
    if (entry.previousDisable !== null && disable?.kind === "toggle" && disable.value !== entry.previousDisable) {
      const result = await writePerformanceSetting(requirements, context, "disableFrameLimit", entry.previousDisable);
      if (result.status !== "request_sent" && result.status !== "unchanged") ok = false;
    }
    if (ok && !sameContext()) return { state: next, restored: false };
    if (ok) {
      const frameRate = controls.find((control) => control.id === entry.frameRateId);
      if (frameRate?.kind === "options" && frameRate.value !== entry.previousFps) {
        const result = await writePerformanceSetting(requirements, context, entry.frameRateId, entry.previousFps);
        if (result.status !== "request_sent" && result.status !== "unchanged") ok = false;
      }
    }
  } else {
    ok = false;
  }
  if (!ok) {
    recordSteamPerformanceDiagnostic("control", { status: "auto_fps_restore_failed" });
    return { state: next, restored: false };
  }
  for (const [id, value] of Object.entries(entry.ownershipPrevious)) {
    next = await rememberAutoSteamSetting(game, next, id, value);
  }
  if (entry.profileWasGlobal && state.supported !== true) {
    syncSteamPerformanceProfile("global", game.liveAppid);
  }
  delete map[game.appid];
  writeRestoreMap(map);
  recordSteamPerformanceDiagnostic("control", { status: "auto_fps_restored" });
  return { state: next, restored: true };
}

async function rememberAutoSteamSetting(
  game: { appid: string; liveAppid: number },
  state: GamePowerOwnerState,
  id: string,
  value: number | boolean,
): Promise<GamePowerOwnerState> {
  if (state.supported !== true || state.explicit_owner !== "pdc" || state.context_appid !== game.appid) return state;
  if (state.steam_settings?.[id] === value) return state;
  try {
    const updated = await updateGameSteamSetting(game.appid, state.revision, id, value);
    if (updated.ok) return updated;
    recordSteamPerformanceDiagnostic("control", { status: "auto_fps_snapshot_failed", control_id: id });
  } catch {
    recordSteamPerformanceDiagnostic("control", { status: "auto_fps_snapshot_failed", control_id: id });
  }
  return state;
}

async function applyDirectClientFpsCap(
  requirements: ReturnType<typeof createPerformanceSettingsDeps>,
  game: { appid: string; liveAppid: number },
  state: GamePowerOwnerState,
  targetFps: number,
  sameContext: () => boolean,
  written: Set<string>,
): Promise<{ state: GamePowerOwnerState; handled: boolean }> {
  const settings = requirements.settings;
  if (!settings) return { state, handled: false };
  let enable: unknown;
  let disable: unknown;
  let current: unknown;
  try {
    enable = settings.get("gamescope_enable_app_target_framerate");
    disable = settings.get("gamescope_disable_framelimit");
    current = settings.get("gamescope_app_target_framerate");
  } catch {
    return { state, handled: false };
  }
  if (typeof enable !== "boolean" || typeof disable !== "boolean"
    || typeof current !== "number" || !Number.isFinite(current)) {
    return { state, handled: false };
  }
  let next = state;
  if (enable !== true) {
    if (!sameContext()) return { state: next, handled: true };
    try {
      settings.set("gamescope_enable_app_target_framerate", true);
      recordSteamPerformanceDiagnostic("control", {
        status: "auto_fps_request_sent", control_id: "gamescope_enable_app_target_framerate",
      });
    } catch {
      recordSteamPerformanceDiagnostic("control", {
        status: "auto_fps_write_failed", control_id: "gamescope_enable_app_target_framerate",
      });
    }
  }
  if (disable === true) {
    if (!sameContext()) return { state: next, handled: true };
    try {
      settings.set("gamescope_disable_framelimit", false);
      written.add("disableFrameLimit");
      next = await rememberAutoSteamSetting(game, next, "disableFrameLimit", false);
      recordSteamPerformanceDiagnostic("control", { status: "auto_fps_request_sent", control_id: "disableFrameLimit" });
    } catch {
      recordSteamPerformanceDiagnostic("control", { status: "auto_fps_write_failed", control_id: "disableFrameLimit" });
    }
  }
  if (!sameContext()) return { state: next, handled: true };
  if (current !== targetFps) {
    try {
      settings.set("gamescope_app_target_framerate", targetFps);
      written.add("appFrameRate");
      next = await rememberAutoSteamSetting(game, next, "appFrameRate", targetFps);
      recordSteamPerformanceDiagnostic("control", {
        status: "auto_fps_request_sent", control_id: "appFrameRate", target_fps: targetFps, value: targetFps,
      });
    } catch {
      recordSteamPerformanceDiagnostic("control", { status: "auto_fps_write_failed", control_id: "appFrameRate" });
    }
  } else {
    next = await rememberAutoSteamSetting(game, next, "appFrameRate", targetFps);
  }
  return { state: next, handled: true };
}

async function applyAutoFpsCap(
  requirements: ReturnType<typeof createPerformanceSettingsDeps>,
  game: { appid: string; liveAppid: number },
  state: GamePowerOwnerState,
  sameContext: () => boolean,
): Promise<AutoFpsCapResult> {
  const written = new Set<string>();
  const cap = state.auto_fps_cap;
  if (!cap?.enabled || cap.target_fps === null) return { state, written, profileRequested: false };
  if (state.supported === true && state.explicit_owner !== "pdc") {
    return { state, written, profileRequested: false };
  }
  const profile = readSteamPerformanceProfile(game.liveAppid);
  if (profile === "unknown") return { state, written, profileRequested: false };
  const restore = captureAutoFpsRestore(requirements, game, state, profile);
  if (!restore) {
    recordSteamPerformanceDiagnostic("control", { status: "auto_fps_unavailable" });
    return { state, written, profileRequested: false };
  }
  if (profile === "global") {
    syncSteamPerformanceProfile("game", game.liveAppid);
    recordSteamPerformanceDiagnostic("control", { status: "auto_fps_profile_requested" });
    return { state, written, profileRequested: true };
  }
  if (profile !== "game") return { state, written, profileRequested: false };
  const context = { scope: "game" as const, runningGameId: game.liveAppid };
  let next = state;
  let controls = readPerformanceSettings(requirements);
  const disable = controls.find((control) => control.id === "disableFrameLimit");
  if (disable?.kind === "toggle" && disable.value === true) {
    if (!sameContext()) return { state: next, written, profileRequested: false };
    const result = await writePerformanceSetting(requirements, context, "disableFrameLimit", false);
    if (result.status === "request_sent" || result.status === "unchanged") {
      written.add("disableFrameLimit");
      next = await rememberAutoSteamSetting(game, next, "disableFrameLimit", false);
      recordSteamPerformanceDiagnostic("control", { status: `auto_fps_${result.status}`, control_id: "disableFrameLimit" });
      controls = readPerformanceSettings(requirements);
    } else {
      recordSteamPerformanceDiagnostic("control", { status: "auto_fps_write_failed", control_id: "disableFrameLimit" });
    }
  }
  const frameRate = controls.find((control) => control.id === "appFrameRate" || control.id === "legacyFrameRate");
  if (!frameRate || frameRate.kind !== "options") {
    const direct = await applyDirectClientFpsCap(
      requirements, game, next, cap.target_fps, sameContext, written,
    );
    if (!direct.handled) {
      recordSteamPerformanceDiagnostic("control", { status: "auto_fps_unavailable" });
    }
    return { state: direct.state, written, profileRequested: false };
  }
  const target = steamFpsCapValue(frameRate.options.map((option) => option.value), cap.target_fps);
  if (target === null) {
    recordSteamPerformanceDiagnostic("control", { status: "auto_fps_no_option", target_fps: cap.target_fps });
    return { state: next, written, profileRequested: false };
  }
  if (!sameContext()) return { state: next, written, profileRequested: false };
  if (frameRate.value !== target) {
    const result = await writePerformanceSetting(requirements, context, frameRate.id, target);
    if (result.status === "request_sent" || result.status === "unchanged") {
      written.add(frameRate.id);
      next = await rememberAutoSteamSetting(game, next, frameRate.id, target);
      recordSteamPerformanceDiagnostic("control", {
        status: `auto_fps_${result.status}`, control_id: frameRate.id, target_fps: cap.target_fps, value: target,
      });
    } else {
      recordSteamPerformanceDiagnostic("control", { status: "auto_fps_write_failed", control_id: frameRate.id });
    }
  } else {
    next = await rememberAutoSteamSetting(game, next, frameRate.id, target);
  }
  return { state: next, written, profileRequested: false };
}

export function startSteamPerformanceOwnership(): () => void {
  let alive = true;
  let pending = false;
  let enteredOwner: string | null = null;
  const deps = createPerformanceSettingsDeps();
  const reconcile = () => {
    if (!alive || pending) return;
    pending = true;
    void runSteamPerformanceTransaction(async () => {
      const game = readRunningGame();
      if (!alive || !game) { enteredOwner = null; return; }
      const sameContext = () => {
        const current = readRunningGame();
        return alive && current?.appid === game.appid && current.liveAppid === game.liveAppid;
      };
      const state = await getGamePowerOwner();
      if (!sameContext() || state.context_appid !== game.appid || state.reset_pending) return;
      let capped: AutoFpsCapResult;
      if (state.auto_fps_cap?.enabled) {
        capped = await applyAutoFpsCap(deps, game, state, sameContext);
      } else {
        const restored = await restoreAutoFpsCap(deps, game, state, sameContext);
        capped = { state: restored.state, written: new Set(), profileRequested: false };
      }
      if (!sameContext()) return;
      const effectiveState = capped.state;
      const ownerKey = `${game.appid}:${game.liveAppid}:${effectiveState.owner}`;
      if (effectiveState.owner === "steam") {
        if (enteredOwner !== ownerKey && await reapplyPowerSettings(game.appid, game.liveAppid, () => alive)) enteredOwner = ownerKey;
        return;
      }
      enteredOwner = ownerKey;
      if (effectiveState.explicit_owner !== "pdc"
        || effectiveState.supported !== true) return;
      const profile = readSteamPerformanceProfile(game.liveAppid);
      if (profile === "unknown") return;
      if (profile === "global") {
        if (!capped.profileRequested) {
          const store = resolveSteamPerformanceStore();
          if (typeof store?.SetGameSpecificProfileEnabled !== "function") return;
          store.SetGameSpecificProfileEnabled(true);
          recordSteamPerformanceDiagnostic("control", { status: "profile_reapply_requested" });
        }
        return;
      }
      for (const control of readPerformanceSettings(deps)) {
        if (!sameContext()) return;
        if (control.kind === "action" || capped.written.has(control.id)) continue;
        const expected = effectiveState.steam_settings?.[control.id];
        if (expected === undefined || expected === control.value) continue;
        const result = await writePerformanceSetting(deps, { scope: "game", runningGameId: game.liveAppid }, control.id, expected);
        recordSteamPerformanceDiagnostic("control", { status: `reconcile_${result.status}`, control_id: control.id });
      }
    }).catch(() => {
      if (alive) recordSteamPerformanceDiagnostic("control", { status: "ownership_unavailable" });
    }).finally(() => { pending = false; });
  };
  const timer = setInterval(reconcile, 2000);
  reconcile();
  return () => { alive = false; clearInterval(timer); };
}
