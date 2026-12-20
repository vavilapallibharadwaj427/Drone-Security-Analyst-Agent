# Deploy to Streamlit Community Cloud

## 1. Check that no key is in the project

```bat
git grep -n --untracked "AQ\." 
git status
```

The first command should print nothing. `.env` and `.streamlit/secrets.toml` should not appear in
the second.

## 2. Push to GitHub

```bat
git add .
git commit -m "Drone Security Analyst Agent"
git push -u origin main
```

## 3. Create the app

1. Open https://share.streamlit.io and sign in with GitHub.
2. Choose **Create app**, then deploy from GitHub.
3. Select the repository, branch `main` and main file `app.py`.
4. Open **Advanced settings** and choose **Python 3.12**.
5. In the **Secrets** box, add your key. Leave the box empty to run in mock mode.

   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```

6. Choose **Deploy**.

## 4. Test as an evaluator would

1. Open the link in a private browser window. It should not ask you to sign in. If it does, open the
   app's **Settings**, then **Sharing**, and make it public.
2. Check that the sidebar says **Live Gemini** (or **Mock mode** if you added no key).
3. Select **Run agent** and watch the alerts appear.
4. Switch to **Real video** and check that the images load.
5. Ask one example question in **Ask the agent**.
6. Turn off **Use Gemini** and check that everything still works.

The app sleeps after a period without visitors, and the first visitor then has to wake it. Open the
link yourself shortly before you expect it to be reviewed.
