import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import {
  BUNDLE_DIR,
  REPO_ROOT,
  compareCodeUnits,
  writeBundleManifest,
} from "./scripts/write-bundle-manifest.mjs";

const ROOT_DIR = path.dirname(fileURLToPath(import.meta.url));

const LICENSE_FILE_PREFIX_RE = /^(?:licen|copying|notice)/i;

/**
 * Resolves the enclosing `node_modules/<pkg>` directory for a bundled module ID.
 */
function findNodeModulePackageDir(moduleId) {
  const cleanId = String(moduleId || "").split("?")[0].replace(/^\0/, "");
  const marker = `${path.sep}node_modules${path.sep}`;
  const lastIdx = cleanId.lastIndexOf(marker);
  if (lastIdx === -1) return null;
  const after = cleanId.slice(lastIdx + marker.length);
  const parts = after.split(path.sep).filter(Boolean);
  if (parts.length === 0) return null;
  const pkgSegments = parts[0].startsWith("@") && parts.length >= 2 ? parts.slice(0, 2) : parts.slice(0, 1);
  return path.join(cleanId.slice(0, lastIdx + marker.length), ...pkgSegments);
}

function readPackageLicenseText(pkgDir) {
  const found = [];
  let entries = [];
  try {
    entries = fs.readdirSync(pkgDir).sort(compareCodeUnits);
  } catch {
    entries = [];
  }
  for (const name of entries) {
    if (!LICENSE_FILE_PREFIX_RE.test(name)) continue;
    const candidate = path.join(pkgDir, name);
    try {
      if (fs.statSync(candidate).isFile()) {
        const text = fs.readFileSync(candidate, "utf8").trim();
        if (text) found.push(text);
      }
    } catch {
      // Skip unreadable entries.
    }
  }
  // KaTeX fonts are licensed under SIL Open Font License 1.1; include if present.
  const katexFontLicense = path.join(pkgDir, "dist", "fonts", "LICENSE");
  if (fs.existsSync(katexFontLicense) && fs.statSync(katexFontLicense).isFile()) {
    const text = fs.readFileSync(katexFontLicense, "utf8").trim();
    if (text) found.push(text);
  }
  return found.join("\n\n");
}

/**
 * Strips legacy .ttf and .woff KaTeX font files from the emitted bundle and
 * rewrites the final CSS so zero broken .woff/.ttf url() references remain (C12, C75).
 */
function woff2OnlyKatexFonts() {
  return {
    name: "ua-woff2-only-katex-fonts",
    enforce: "post",
    generateBundle(_options, bundle) {
      let cssChecked = 0;
      for (const key of Object.keys(bundle)) {
        if (/\.(?:ttf|woff)$/i.test(key)) {
          delete bundle[key];
        }
      }
      for (const asset of Object.values(bundle)) {
        if (asset.type === "asset" && asset.fileName.endsWith(".css")) {
          cssChecked += 1;
          const cssText =
            typeof asset.source === "string"
              ? asset.source
              : Buffer.from(asset.source).toString("utf8");
          // Strip `,url(...woff)format(...)` or `url(...ttf)format(...),` in minified or formatted CSS.
          const cleaned = cssText
            .replace(/,\s*url\([^)]*\.(?:woff|ttf)(?:[?#][^)]*)?\)\s*format\([^)]*\)/gi, "")
            .replace(/url\([^)]*\.(?:woff|ttf)(?:[?#][^)]*)?\)\s*format\([^)]*\)\s*,/gi, "");
          if (/url\([^)]*\.(?:woff|ttf)(?:[?#][^)]*)?\)/i.test(cleaned)) {
            throw new Error(
              `ua-woff2-only-katex-fonts: remaining .woff/.ttf reference found in ${asset.fileName}`,
            );
          }
          asset.source = cleaned;
        }
      }
      if (cssChecked === 0) {
        throw new Error("ua-woff2-only-katex-fonts: no emitted CSS asset found to strip .woff/.ttf URLs");
      }
    },
  };
}

/**
 * Emits a deterministic `THIRD_PARTY_LICENSES.txt` alongside the compiled bundle
 * containing license notices for every bundled third-party package (C13, C75).
 */
function emitThirdPartyLicenses() {
  return {
    name: "ua-emit-third-party-licenses",
    generateBundle() {
      const packages = new Map();
      for (const moduleId of this.getModuleIds()) {
        const pkgDir = findNodeModulePackageDir(moduleId);
        if (!pkgDir) continue;
        const pkgJsonPath = path.join(pkgDir, "package.json");
        if (!fs.existsSync(pkgJsonPath)) continue;
        let meta;
        try {
          meta = JSON.parse(fs.readFileSync(pkgJsonPath, "utf8"));
        } catch {
          // Ignore unreadable non-package directories.
          continue;
        }
        const name = String(meta.name || "").trim();
        const version = String(meta.version || "").trim();
        if (!name) continue;
        const key = `${name}@${version}`;
        if (packages.has(key)) continue;
        const rawLicenseField =
          typeof meta.license === "string"
            ? meta.license.trim()
            : String(meta.license?.type || "").trim();
        const licenseText = readPackageLicenseText(pkgDir);
        if (!licenseText && !rawLicenseField) {
          throw new Error(
            `ua-emit-third-party-licenses: bundled package ${name}@${version} has neither a license file nor a package.json license field`,
          );
        }
        const licenseField = rawLicenseField || "See license text below";
        packages.set(key, { name, version, license: licenseField, licenseText });
      }

      const sorted = Array.from(packages.values()).sort((a, b) =>
        compareCodeUnits(`${a.name}@${a.version}`, `${b.name}@${b.version}`),
      );
      const header = [
        "Third-Party Software Licenses for Universal Agents Knowledge Workspace",
        "======================================================================",
        "Generated automatically during `npm run build` in `knowledge_ui/`.",
        "Includes bundled JavaScript, CSS, KaTeX WOFF2, and visual-language WOFF2 font assets.",
        "",
      ].join("\n");

      const sections = sorted.map(pkg => {
        const title = `${pkg.name} ${pkg.version} (${pkg.license})`;
        const rule = "-".repeat(title.length);
        const body = pkg.licenseText || `License: ${pkg.license}`;
        return `${title}\n${rule}\n${body}\n`;
      });

      // Include SIL OFL 1.1 notices for visual-language WOFF2 fonts imported via
      // visual_language/visual_language.css (outside node_modules).
      const fontLicensesPath = path.join(REPO_ROOT, "visual_language", "fonts", "LICENSES.txt");
      if (!fs.existsSync(fontLicensesPath) || !fs.statSync(fontLicensesPath).isFile()) {
        throw new Error(
          `ua-emit-third-party-licenses: missing bundled font licenses file at ${fontLicensesPath}`,
        );
      }
      const fontLicensesText = fs.readFileSync(fontLicensesPath, "utf8").trim();
      if (!fontLicensesText) {
        throw new Error(
          `ua-emit-third-party-licenses: bundled font licenses file is empty at ${fontLicensesPath}`,
        );
      }
      sections.push(`${fontLicensesText}\n`);

      this.emitFile({
        type: "asset",
        fileName: "THIRD_PARTY_LICENSES.txt",
        source: `${header}\n${sections.join("\n")}`,
      });
    },
  };
}

/**
 * Records all non-`node_modules` repo files compiled into the bundle (including
 * shared classic-view modules under `assistant_gateway/onboarding_web/assets/`)
 * and writes `knowledge_ui/bundle-manifest.json` only after a successful build
 * into the committed bundle directory (C103, C106).
 */
function emitBundleManifest() {
  let bundledRepoFiles = [];
  return {
    name: "ua-emit-bundle-manifest",
    enforce: "post",
    generateBundle() {
      const files = new Set();
      for (const moduleId of this.getModuleIds()) {
        const cleanId = String(moduleId || "").split("?")[0];
        if (!cleanId || cleanId.startsWith("\0")) continue;
        if (/(?:^|[\\/])node_modules(?:[\\/]|$)/.test(cleanId)) continue;
        const absPath = path.resolve(cleanId);
        const rel = path.relative(REPO_ROOT, absPath).split(path.sep).join("/");
        if (!rel || rel === ".." || rel.startsWith("../") || path.isAbsolute(rel)) continue;
        try {
          if (fs.statSync(absPath).isFile()) {
            files.add(rel);
          }
        } catch {
          // Ignore virtual or non-file module IDs.
        }
      }
      bundledRepoFiles = Array.from(files).sort(compareCodeUnits);
    },
    writeBundle(options) {
      if (!options?.dir || path.resolve(options.dir) !== BUNDLE_DIR) return;
      writeBundleManifest({ extraRepoFiles: bundledRepoFiles });
    },
  };
}

export default defineConfig({
  root: ROOT_DIR,
  base: "/knowledge-assets/",
  plugins: [react(), woff2OnlyKatexFonts(), emitThirdPartyLicenses(), emitBundleManifest()],
  build: {
    outDir: BUNDLE_DIR,
    emptyOutDir: true,
    sourcemap: false,
    cssCodeSplit: false,
    assetsInlineLimit: 0,
    rolldownOptions: {
      output: {
        // Keep Mermaid (and its diagram/graph deps) in one strictly lazy chunk so
        // pages without diagrams never download or parse Mermaid (C75.3).
        codeSplitting: {
          groups: [
            {
              name: "vendor-shared",
              priority: 20,
              test: /(?:vite\/preload-helper|[\\/]node_modules[\\/]dompurify[\\/])/,
            },
            {
              name: "mermaid-vendor",
              priority: 10,
              test: /[\\/]node_modules[\\/](?:mermaid|@mermaid-js|cytoscape|dagre-d3-es|d3-|khroma|stylis|elkjs|chevrotain|langium|lodash-es|es-toolkit|dayjs|@braintree\/sanitize-url|uuid|internmap|delaunator|robust-predicates|d3[\\/])/,
            },
          ],
        },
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
