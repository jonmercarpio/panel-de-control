import { toaster } from "@decky/api";
import { getGamePowerOwner, updateGameSteamSetting, type GamePowerOwnerState } from "../api";
import { translate } from "../i18n";
import { readRunningGame } from "../tdp/runningGame";
import { createPerformanceSettingsDeps } from "./performanceSettingsRuntime";
import { acceptsValue, keepsSetting, readPerformanceSettings, steamFpsCapValue, writePerformanceSetting } from "./performanceSettings";
import { readSteamPerformanceProfile, resolveSteamPerformanceStore, syncSteamPerformanceProfile } from "./performanceRuntime";
import { recordSteamPerformanceDiagnostic } from "./performanceDiagnostics";
import { readString, writeString } from "../system/pdcStorage";

let transaction: Promise<unknown> = Promise.resolve();
export function runSteamPerformanceTransaction<T>(operation: () => Promise<T>): Promise<T> {
  const next = transaction.then(operation, operation);
  transaction = next.catch(() => undefined);
  return next;
}

let panelWrites = 0;
/** Marks what `write` sends to Steam's settings as Panel's, so it is not read as the user moving Steam's slider. */
export function asPanelWrite<T>(write: () => T): T {
  panelWrites += 1;
  try { return write(); } finally { panelWrites -= 1; }
}
export function panelIsWriting(): boolean { return panelWrites > 0; }

export interface PowerSettingsStore {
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
      await asPanelWrite(() => setValue(value));
      requested = true;
    }
    if (!sameContext()) return requested;
    await asPanelWrite(() => setEnabled(enabled));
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
    await asPanelWrite(() => setEnabled(false));
  }
  if (!sameContext()) return false;
  recordSteamPerformanceDiagnostic("control", { status: "steam_power_reset_requested" });
  return true;
}

export async function reapplySteamPowerSettings(stableAppid: string, liveAppid: number): Promise<boolean> {
  try { return await reapplyPowerSettings(stableAppid, liveAppid, () => true); }
  catch { recordSteamPerformanceDiagnostic("control", { status: "steam_power_reapply_failed" }); return false; }
}

const RESTORE_ATTEMPTS = 5;
const RESTORE_PAUSE_MS = 60_000;

interface ControlTrack {
  saved: number | boolean;
  /** Read in Steam with the saved value. Only then is a later difference somebody's choice. */
  confirmed: boolean;
  /** Writes to Steam, or saves of `chosen`, that have not landed. */
  attempts: number;
  /** When the last of them went out: after a pause there is another round. */
  tried?: number;
  chosen?: number | boolean;
  /** The player already knows `chosen` could not be saved. */
  warned?: boolean;
}

const tracks = new Map<string, ControlTrack>();
/** What was read before no longer proves that Steam has the saved values: they have to be read again. */
export function forgetSteamReadings(): void { tracks.clear(); }

/**
 * Each saved value is restored when the game, its owner, its Steam profile, the screen or that saved value changes, and
 * when its control comes back. Display controls are left alone outside the built-in screen.
 * Once it has been read back from Steam, a later difference is a choice made in Steam's own menu and replaces it.
 * Without that proof nothing is saved.
 */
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
        asPanelWrite(() => requirements.settings!.set("gamescope_enable_app_target_framerate", entry.previousEnable!));
      }
      if (entry.previousDisable !== null && disable !== entry.previousDisable) {
        asPanelWrite(() => requirements.settings!.set("gamescope_disable_framelimit", entry.previousDisable!));
      }
      if (current !== entry.previousFps) {
        asPanelWrite(() => requirements.settings!.set("gamescope_app_target_framerate", entry.previousFps));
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
  if (state.supported !== true) {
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
      asPanelWrite(() => settings.set("gamescope_enable_app_target_framerate", true));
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
      asPanelWrite(() => settings.set("gamescope_disable_framelimit", false));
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
      asPanelWrite(() => settings.set("gamescope_app_target_framerate", targetFps));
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
  let trackedOwner: string | null = null;
  const restoreAgain = () => { trackedOwner = null; forgetSteamReadings(); };
  restoreAgain();
  const deps = createPerformanceSettingsDeps();
  const reconcile = () => {
    if (!alive || pending) return;
    pending = true;
    void runSteamPerformanceTransaction(async () => {
      const game = readRunningGame();
      if (!alive || !game) { enteredOwner = null; restoreAgain(); return; }
      const sameContext = () => {
        const current = readRunningGame();
        return alive && current?.appid === game.appid && current.liveAppid === game.liveAppid;
      };
      const state = await getGamePowerOwner().catch((error) => { restoreAgain(); throw error; });
      if (!sameContext() || state.context_appid !== game.appid || state.reset_pending) { restoreAgain(); return; }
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
        restoreAgain();
        if (enteredOwner !== ownerKey && await reapplyPowerSettings(game.appid, game.liveAppid, () => alive)) enteredOwner = ownerKey;
        return;
      }
      enteredOwner = ownerKey;
      if (effectiveState.explicit_owner !== "pdc"
        || effectiveState.supported !== true) { restoreAgain(); return; }
      const profile = readSteamPerformanceProfile(game.liveAppid);
      if (profile !== "game") restoreAgain();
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
      if (trackedOwner !== ownerKey) { tracks.clear(); trackedOwner = ownerKey; }
      const controls = readPerformanceSettings(deps).filter(({ id }) => keepsSetting(deps, id));
      for (const id of tracks.keys()) if (!controls.some((control) => control.id === id)) tracks.delete(id);
      let revision = effectiveState.revision;
      for (const control of controls) {
        if (!sameContext()) return;
        if (capped.written.has(control.id)) continue;
        // Another screen may have been plugged in during the previous write.
        if (!keepsSetting(deps, control.id)) { tracks.delete(control.id); continue; }
        const saved = effectiveState.steam_settings?.[control.id];
        if (control.kind === "action" || saved === undefined) continue;
        let track = tracks.get(control.id);
        if (!track || track.saved !== saved) {
          track = { saved, confirmed: false, attempts: 0 };
          tracks.set(control.id, track);
        }
        if (control.value === saved) {
          Object.assign(track, { confirmed: true, attempts: 0, chosen: undefined });
          continue;
        }
        // Steam had to move a value the control no longer offers.
        if (track.confirmed && !acceptsValue(control, saved)) { tracks.delete(control.id); continue; }
        if (track.confirmed && track.chosen !== control.value) { Object.assign(track, { chosen: control.value, attempts: 0, warned: false }); continue; }
        if (track.attempts >= RESTORE_ATTEMPTS) {
          if (Date.now() - track.tried! < RESTORE_PAUSE_MS) continue;
          track.attempts = 0;
        }
        track.tried = Date.now();
        if (!track.confirmed) {
          const result = await writePerformanceSetting(deps, { scope: "game", runningGameId: game.liveAppid }, control.id, saved);
          if (result.status === "request_sent" || result.status === "failed") track.attempts += 1;
          recordSteamPerformanceDiagnostic("control", { status: `reconcile_${result.status}`, control_id: control.id });
          continue;
        }
        track.attempts += 1;
        const result = await updateGameSteamSetting(game.appid, revision, control.id, control.value);
        recordSteamPerformanceDiagnostic("control", { status: result.ok ? "steam_choice_saved" : "steam_choice_rejected", control_id: control.id });
        if (!result.ok) {
          // Something else was saved first: with its revision this one goes in.
          if (result.detail === "stale_revision") { track.attempts -= 1; revision = result.revision; }
          else if (result.detail === "steam_setting_save_failed" && track.attempts >= RESTORE_ATTEMPTS && !track.warned) {
            track.warned = true;
            toaster.toast({ title: translate("steam.performance.title"), body: translate("steam.performance.writeFailed") });
          }
          continue;
        }
        revision = result.revision;
        tracks.set(control.id, { saved: control.value, confirmed: true, attempts: 0 });
      }
    }).catch(() => {
      if (alive) recordSteamPerformanceDiagnostic("control", { status: "ownership_unavailable" });
    }).finally(() => { pending = false; });
  };
  const timer = setInterval(reconcile, 2000);
  reconcile();
  return () => { alive = false; clearInterval(timer); };
}
