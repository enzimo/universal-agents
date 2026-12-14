import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const ROOT_DIR = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.resolve(
  ROOT_DIR,
  "../assistant_gateway/onboarding_web/assets/knowledge_app",
);

/**
 * Strips legacy .ttf and .woff KaTeX font files from the CSS and emitted bundle
 * so only compact .woff2 fonts are committed to git (C12).
 */
function woff2OnlyKatexFonts() {
  return {
    name: "ua-woff2-only-katex-fonts",
    generateBundle(_options, bundle) {
      for (const key of Object.keys(bundle)) {
        if (/\.(?:ttf|woff)$/i.test(key)) {
          delete bundle[key];
        }
      }
      for (const asset of Object.values(bundle)) {
        if (asset.type === "asset" && asset.fileName.endsWith(".css") && typeof asset.source === "string") {
          asset.source = asset.source.replace(
            /,url\([^)]+\.(?:woff|ttf)\)\s*format\(["'](?:woff|truetype)["']\)/gi,
            "",
          );
        }
      }
    },
  };
}

export default defineConfig({
  root: ROOT_DIR,
  base: "/knowledge-assets/",
  plugins: [react(), woff2OnlyKatexFonts()],
  build: {
    outDir: OUT_DIR,
    emptyOutDir: true,
    sourcemap: false,
    cssCodeSplit: false,
    assetsInlineLimit: 0,
    rolldownOptions: {
      output: {
        codeSplitting: false,
        comments: { legal: false },
        entryFileNames: "assets/knowledge-app.js",
        chunkFileNames: "assets/[name].js",
        assetFileNames(assetInfo) {
          const name = String(assetInfo.name || "");
          if (name.endsWith(".css")) return "assets/knowledge-app.css";
          return "assets/[name][extname]";
        },
      },
    },
  },
});
