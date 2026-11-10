# FastFIB web UI

Vite + React + TypeScript. Use the [repository setup and launcher](../../docs/development.md)
and read the [UI conventions](../../docs/reference/web-ui.md) before changing
components, styles, copy, or interaction.

## Development options

Run commands in this file from `apps/web/`. `npm run dev` starts Vite and the
backend, preferring backend port 8000 and choosing a free port if needed.
To pin a backend port:

```bash
FASTFIB_DEV_API_PORT=8010 npm run dev
```

The backend runs as `uv run fastfib-server --reload` in the repository's root uv
project. `FASTFIB_DEV_API_HOST` sets the address it binds (default `127.0.0.1`).

`npm run dev` asks at start who may open FastFIB: this computer only, or other
computers on the network too. The development server has no password, so on
the network anyone who can reach the machine can read, write and delete the
developer's files through FastFIB. `FASTFIB_DEV_ACCESS=local` or
`FASTFIB_DEV_ACCESS=network` answers in advance; without a terminal (scripts,
tests) it is `local`. `npm run dev:ui` follows the same variable.

To run only the frontend against an already running backend:

```bash
FASTFIB_DEV_API_TARGET=http://127.0.0.1:8010 npm run dev:ui
```

## Checks

Run the relevant checks for a frontend change:

```bash
npm test
npm run typecheck
npm run lint
npm run format:check
npm run build
```

`npm run lint` (ESLint) refuses misuse of React hooks and reports effects whose
dependency list leaves something out; where that is on purpose, a comment at
the effect says when it runs.

For browser interactions, run the Playwright suite. Install its Chromium browser
once if it is missing:

```bash
npx playwright install chromium
npm run test:e2e
```

The browser suite starts Vite and uses API fixtures; compute jobs and local
microscopy datasets are unnecessary. Review screenshots are generated in
`test-results/` and ignored by Git. Use the
[verification matrix](../../docs/reference/web-ui.md#verification) for manual review.

## Dependency overrides

Neuroglancer depends on the `ikonate` icon set, and only on its SVG files.
`ikonate` also declares the dependencies of its own demo scripts (`jsdom`,
`xmldom` and `pretty`), which nothing here runs. The `overrides` in
`package.json` replace those unmaintained versions with current ones so that
`npm audit` stays clean; they do not change what is built. `js-beautify`, `glob`
and `minimatch` (used only by `pretty`) are overridden at the top level because
npm 10 applies nested overrides only one level deep.
