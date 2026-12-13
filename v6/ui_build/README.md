# VisualOcean console

The standalone server and the MCP App both serve `../ui/visualocean_app.html`. Users can run the committed file without Node.js.

To rebuild with Node.js 20 or newer and npm, run these commands in `v6/ui_build`.

```sh
npm ci --ignore-scripts
npm run build
npm test
```

The test builds in memory and compares the result byte for byte with the committed HTML. The build checks the package names, versions and license text of dependencies contributing bytes against [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). Review bundled dependencies inside upstream packages when updating the lockfile. The generated HTML includes the console notices for offline use.
