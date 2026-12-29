REPLACEMENT PACKAGE — copy over the project folder, maintaining paths.

Copy app.py, requirements.txt, recognizer.py, index.html and static/app.js, static/faces.js.
Keep your existing static/style.css, models/, prepare.py and other project files.
Do not upload private reference embeddings to GitHub. The backend requires
REFERENCE_EMBEDDINGS_JSON on Render: the JSON contents from your own consented
reference data (existing local data/babo.json). If already set, leave it alone.
Add data/babo.json to .gitignore and remove it from Git tracking if necessary.
Previously published data may remain in Git history.

1. Commit the replacements and push to main.
2. Wait for Render and GitHub Pages to deploy.
3. Open https://babo-detector-backend.onrender.com/api/health.
   It must show ready:true, api_version:2, reference_count > 0, and threshold.
4. In PowerShell, test a consented reference photograph:
   curl.exe -F "image=@test.jpg" "https://babo-detector-backend.onrender.com/api/detect"
   Each face must contain box, match (boolean), and score. A known reference
   should match. If not, compare the score with threshold and check the data.
5. Open https://seomopool.github.io/babo-detector/; hard refresh (Ctrl+Shift+R).
   The original CSS classes, rainbow effects, camera and photo input are retained.
   The labels are Match/No match rather than attributing a sexual orientation.
   Photos/camera frames go to Render; only use consenting participants.

The API contract and syntax can be tested without real photos. Real model
accuracy, Render RAM usage, browser display and live deployment are unverified.
The existing model binaries and CSS are not bundled, because they already exist
in your project. Do not delete them.
