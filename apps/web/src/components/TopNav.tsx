import { NavLink } from "react-router";

import { cx } from "../lib/cx";
import { IconButton } from "../ui/Button";
import { Tooltip } from "../ui/Tooltip";
import { useJobs } from "./JobsProvider";
import ThemeToggle from "./ThemeToggle";
import styles from "./TopNav.module.css";

const navItems: Array<{ to: string; label: string }> = [
  { to: "/preprocess", label: "Preprocess" },
  { to: "/align", label: "Align" },
  { to: "/denoise", label: "Denoise" },
  { to: "/neuroglancer", label: "Neuroglancer" },
];

export default function TopNav({
  activityOpen,
  onToggleActivity,
}: {
  activityOpen: boolean;
  onToggleActivity: () => void;
}) {
  const jobs = useJobs();
  const activeJobs = jobs.jobs.filter((job) => job.status === "running" || job.status === "queued").length;

  return (
    <header className={styles.header}>
      <div className={styles.left}>
        <NavLink to="/" className={styles.brand} aria-label="FastFIB home">
          FastFIB
        </NavLink>
        <nav className={styles.nav} aria-label="Primary">
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) => cx(styles.navLink, isActive && styles.navLinkActive)}
            >
              {item.label}
            </NavLink>
          ))}
          {/* Not part of the usual workflow: set apart after a divider. */}
          <span className={styles.navDivider} aria-hidden="true" />
          <Tooltip
            placement="bottom"
            content="Train a new model from scratch. Not part of the usual workflow; most data only needs Denoise."
          >
            <NavLink to="/pretrain" className={({ isActive }) => cx(styles.navLink, isActive && styles.navLinkActive)}>
              Pretrain
            </NavLink>
          </Tooltip>
        </nav>
      </div>
      <div className={styles.right}>
        <IconButton
          label={activityOpen ? "Close activity" : "Open activity"}
          variant={activityOpen ? "secondary" : "quiet"}
          aria-pressed={activityOpen}
          className={styles.activityButton}
          onClick={onToggleActivity}
        >
          <svg className={styles.activityGlyph} viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <rect x="2" y="2.5" width="12" height="11" rx="2" stroke="currentColor" strokeWidth="1.25" />
            <path d="M9.5 3v10" stroke="currentColor" strokeWidth="1.25" />
          </svg>
          {activeJobs > 0 ? <span className={styles.count}>{activeJobs > 9 ? "9+" : activeJobs}</span> : null}
        </IconButton>
        <ThemeToggle />
      </div>
    </header>
  );
}
