import { Route, Routes } from "react-router";

import AppShell from "./components/AppShell";
import JobsProvider from "./components/JobsProvider";
import PersistentPageOutlet from "./components/PersistentPageOutlet";
import NeuroglancerViewerPage from "./pages/NeuroglancerViewerPage";

export default function App() {
  return (
    <Routes>
      <Route path="/neuroglancer/viewer" element={<NeuroglancerViewerPage />} />
      <Route
        element={
          <JobsProvider>
            <AppShell />
          </JobsProvider>
        }
      >
        <Route path="*" element={<PersistentPageOutlet />} />
      </Route>
    </Routes>
  );
}
