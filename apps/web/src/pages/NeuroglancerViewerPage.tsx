import { useEffect, useRef, useState } from "react";

import { openNeuroglancerDataset } from "../api/neuroglancer";
import { Alert } from "../ui/Feedback";
import styles from "./NeuroglancerViewerPage.module.css";

function parseViewerRequest() {
  const params = new URLSearchParams(window.location.search);
  const datasetId = params.get("dataset_id") ?? "";
  const layerIds = params.getAll("layer_id").filter(Boolean);
  const libraryRoot = params.get("library_root") ?? undefined;
  const includeSegmentationVolume = params.get("volume") === "1";
  return { datasetId, layerIds, libraryRoot, includeSegmentationVolume };
}

type EmbeddedViewer = ReturnType<
  Awaited<typeof import("neuroglancer/unstable/ui/default_viewer.js")>["makeDefaultViewer"]
>;
type EmbeddedHashBinding = InstanceType<
  Awaited<typeof import("neuroglancer/unstable/ui/url_hash_binding.js")>["UrlHashBinding"]
>;

export default function NeuroglancerViewerPage() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let disposed = false;
    let rafId: number | null = null;
    let viewer: EmbeddedViewer | null = null;
    let hashBinding: EmbeddedHashBinding | null = null;
    document.documentElement.classList.add("fastfibNeuroglancerRoot");
    document.body.classList.add("fastfibNeuroglancerBody");

    async function startViewer() {
      const target = containerRef.current;
      if (!target) return;

      try {
        await import("neuroglancer");
        const [{ makeDefaultViewer }, { setDefaultInputEventBindings }] = await Promise.all([
          import("neuroglancer/unstable/ui/default_viewer.js"),
          import("neuroglancer/unstable/ui/default_input_event_bindings.js"),
        ]);

        if (disposed) return;

        viewer = makeDefaultViewer({
          target,
          showLayerDialog: false,
          resetStateWhenEmpty: false,
        });
        setDefaultInputEventBindings(viewer.inputEventBindings);

        if (window.location.hash.startsWith("#!")) {
          const { UrlHashBinding } = await import("neuroglancer/unstable/ui/url_hash_binding.js");
          if (disposed) return;
          hashBinding = new UrlHashBinding(viewer.state, viewer.dataSourceProvider.sharedKvStoreContext);
          hashBinding.updateFromUrlHash();
        } else {
          const { datasetId, layerIds, libraryRoot, includeSegmentationVolume } = parseViewerRequest();
          if (!datasetId) {
            throw new Error("Missing Neuroglancer dataset id.");
          }
          const data = await openNeuroglancerDataset({
            datasetId,
            layerIds: layerIds.length > 0 ? layerIds : undefined,
            libraryRoot,
            includeSegmentationVolume,
            publicBaseUrl: window.location.origin,
          });
          if (disposed) return;
          viewer.state.reset();
          viewer.state.restoreState(data.state);
          viewer.sidePanelManager?.reset?.();
        }

        if (disposed) return;
        rafId = window.requestAnimationFrame(() => {
          rafId = null;
          if (disposed) return;
          viewer?.display?.resizeCallback?.();
          viewer?.display?.scheduleRedraw?.();
        });
      } catch (err) {
        if (disposed) return;
        setError(err instanceof Error ? err.message : "Failed to start Neuroglancer.");
      }
    }

    void startViewer();
    return () => {
      disposed = true;
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      document.documentElement.classList.remove("fastfibNeuroglancerRoot");
      document.body.classList.remove("fastfibNeuroglancerBody");
      const disposeSafely = (resource: { dispose?: () => void } | null) => {
        try {
          resource?.dispose?.();
        } catch {
          return;
        }
      };
      disposeSafely(hashBinding);
      disposeSafely(viewer);
    };
  }, []);

  return (
    <div className={styles.page}>
      <div ref={containerRef} id="neuroglancer-container" className={styles.container} />
      {error ? (
        <Alert tone="danger" role="alert" className={styles.error}>
          {error}
        </Alert>
      ) : null}
    </div>
  );
}
