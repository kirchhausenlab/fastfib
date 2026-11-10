import { useEffect, useMemo, useState } from "react";
import { Navigate, useLocation } from "react-router";

import AlignPage from "../pages/AlignPage";
import DenoisePage from "../pages/DenoisePage";
import HomePage from "../pages/HomePage";
import NeuroglancerPage from "../pages/NeuroglancerPage";
import PreprocessPage from "../pages/PreprocessPage";
import PretrainPage from "../pages/PretrainPage";
import { cx } from "../lib/cx";
import styles from "./PersistentPageOutlet.module.css";
import { normalizePathname } from "../lib/paths";

type PageDefinition = {
  path: string;
  render: () => JSX.Element;
};

const pageDefinitions: PageDefinition[] = [
  { path: "/", render: () => <HomePage /> },
  { path: "/preprocess", render: () => <PreprocessPage /> },
  { path: "/align", render: () => <AlignPage /> },
  { path: "/denoise", render: () => <DenoisePage /> },
  { path: "/neuroglancer", render: () => <NeuroglancerPage /> },
  { path: "/pretrain", render: () => <PretrainPage /> },
];

const knownPaths = new Set(pageDefinitions.map((page) => page.path));

export default function PersistentPageOutlet() {
  const location = useLocation();
  const activePath = normalizePathname(location.pathname);
  const isKnownPath = knownPaths.has(activePath);
  const [visitedPaths, setVisitedPaths] = useState<Set<string>>(() => new Set<string>(isKnownPath ? [activePath] : []));

  useEffect(() => {
    if (!isKnownPath) return;
    setVisitedPaths((prev) => {
      if (prev.has(activePath)) return prev;
      const next = new Set(prev);
      next.add(activePath);
      return next;
    });
  }, [activePath, isKnownPath]);

  const pagesToRender = useMemo(
    () => pageDefinitions.filter((definition) => visitedPaths.has(definition.path)),
    [visitedPaths],
  );

  if (!isKnownPath) {
    return <Navigate to="/" replace />;
  }

  return (
    <>
      {pagesToRender.map((page) => {
        const active = page.path === activePath;
        return (
          <div key={page.path} className={cx(styles.page, active && styles.active)} aria-hidden={!active}>
            {page.render()}
          </div>
        );
      })}
    </>
  );
}
