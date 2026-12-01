// Copies the version in package.json into the iOS project (Android reads package.json directly).
// 0.4.0 -> MARKETING_VERSION 0.4.0, CURRENT_PROJECT_VERSION 400. Run by `npm run cap:sync`.
import fs from 'node:fs';

const { version } = JSON.parse(fs.readFileSync('package.json', 'utf8'));
const [major, minor, patch] = version.split('.').map((n) => parseInt(n, 10) || 0);
const build = major * 10000 + minor * 100 + patch;
const file = 'ios/App/App.xcodeproj/project.pbxproj';
if (!fs.existsSync(file)) process.exit(0);
const before = fs.readFileSync(file, 'utf8');
const after = before
  .replace(/MARKETING_VERSION = [^;]+;/g, `MARKETING_VERSION = ${version};`)
  .replace(/CURRENT_PROJECT_VERSION = [^;]+;/g, `CURRENT_PROJECT_VERSION = ${build};`);
if (after !== before) fs.writeFileSync(file, after);
console.log(`iOS version ${version} (${build})`);
