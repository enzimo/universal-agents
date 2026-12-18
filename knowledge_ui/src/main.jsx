import React from "react";
import { createRoot } from "react-dom/client";
import "katex/dist/katex.min.css";
import "../../visual_language/visual_language.css";
import "./styles/workspace.css";
import { KnowledgeApp } from "./App.jsx";

const container = document.getElementById("knowledge-root");
if (container) {
  createRoot(container).render(
    <React.StrictMode>
      <KnowledgeApp />
    </React.StrictMode>,
  );
}
