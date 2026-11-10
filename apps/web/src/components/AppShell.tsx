import { useState } from "react";
import { Outlet } from "react-router";

import { cx } from "../lib/cx";
import ActivityPanel from "./ActivityPanel";
import TopNav from "./TopNav";
import styles from "./AppShell.module.css";

export default function AppShell() {
  const [activityOpen, setActivityOpen] = useState(() => window.matchMedia("(min-width: 1101px)").matches);

  return (
    <div className={styles.shell}>
      <TopNav activityOpen={activityOpen} onToggleActivity={() => setActivityOpen((current) => !current)} />
      <div className={cx(styles.body, activityOpen && styles.bodyActivityOpen)}>
        <main className={styles.main}>
          <Outlet />
        </main>
        {activityOpen ? (
          <>
            <button
              className={styles.backdrop}
              type="button"
              aria-label="Close activity"
              onClick={() => setActivityOpen(false)}
            />
            <ActivityPanel onClose={() => setActivityOpen(false)} />
          </>
        ) : null}
      </div>
    </div>
  );
}
