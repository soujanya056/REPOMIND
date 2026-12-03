import {
  FolderGit2Icon,
  LayoutDashboardIcon,
  SearchIcon,
  SettingsIcon,
  SparklesIcon,
  type Icon,
} from "@/components/icons";

export const NAV_ITEMS: { href: string; label: string; icon: Icon }[] = [
  { href: "/", label: "Dashboard", icon: LayoutDashboardIcon },
  { href: "/repositories", label: "Repositories", icon: FolderGit2Icon },
  { href: "/search", label: "Semantic Search", icon: SearchIcon },
  { href: "/assistant", label: "Ask AI", icon: SparklesIcon },
  { href: "/settings", label: "Settings", icon: SettingsIcon },
];

export function isActive(pathname: string, href: string): boolean {
  return href === "/" ? pathname === "/" : pathname === href || pathname.startsWith(`${href}/`);
}
