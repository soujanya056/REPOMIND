"use client";

import { useSyncExternalStore } from "react";

/** Per-browser interface preferences. Nothing here is sent anywhere on its own. */
export interface Preferences {
  sidebarCollapsed: boolean;
  searchTopK: number;
  assistantTopK: number;
}

export const SEARCH_TOP_K_OPTIONS = [3, 5, 10, 20];
export const ASSISTANT_TOP_K_OPTIONS = [3, 5, 10];

const STORAGE_KEY = "repomind.preferences";
const DEFAULTS: Preferences = { sidebarCollapsed: false, searchTopK: 5, assistantTopK: 5 };

let current: Preferences | null = null;
const listeners = new Set<() => void>();

function load(): Preferences {
  try {
    const stored = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "{}") as Partial<Preferences>;
    return {
      sidebarCollapsed: stored.sidebarCollapsed === true,
      searchTopK: SEARCH_TOP_K_OPTIONS.includes(stored.searchTopK ?? 0)
        ? (stored.searchTopK as number)
        : DEFAULTS.searchTopK,
      assistantTopK: ASSISTANT_TOP_K_OPTIONS.includes(stored.assistantTopK ?? 0)
        ? (stored.assistantTopK as number)
        : DEFAULTS.assistantTopK,
    };
  } catch {
    return DEFAULTS;
  }
}

const getSnapshot = () => (current ??= load());
const getServerSnapshot = () => DEFAULTS;

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function updatePreferences(patch: Partial<Preferences>) {
  current = { ...getSnapshot(), ...patch };
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(current));
  } catch {
    // Storage can be unavailable (private mode); the preference still applies for this visit.
  }
  listeners.forEach((listener) => listener());
}

export function usePreferences(): Preferences {
  return useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
}
