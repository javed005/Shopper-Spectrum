# Shopper Spectrum in Google Colab

Use a standard CPU runtime. You need the notebook and the matching project ZIP. The ZIP already contains the source, original CSV, trained models, figures, tests and reports. Keep it compressed for Colab.

## Open the app in two steps

1. In [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select `Shopper_Spectrum_Complete_Notebook.ipynb`. Connect and run **section 1**. Choose `Shopper_Spectrum_Complete_Project.zip` when the upload button appears. Wait for **Setup complete**.
2. Run the first cell of **section 12** and click **Open Shopper Spectrum** in the new output. Keep the runtime connected. The link belongs to the active session and expires when it ends.

For a complete rebuild, choose **Runtime → Run all** and provide the ZIP in section 1. First-time package installation and model training can take a few minutes. Section 11 runs the tests. Section 12 opens the app with the rebuilt results. No API key, Drive mount, GPU or public tunnel is needed.

## Try both features

| Page | What to do | Expected result with the supplied models |
| --- | --- | --- |
| Customer segmentation | Choose **Four business segments**. Enter 30 days, 4 invoices and 1300 spend. Click **Predict cluster**. | **Regular** with a JSON download. Zero spend shows a validation message. |
| Product recommendations | Enter **WHITE HANGING HEART T-LIGHT HOLDER**. Select the exact name and click **Get recommendations**. | Five related items. **RED HANGING HEART T-LIGHT HOLDER** ranks first. A CSV download is available. |
| Analysis and findings | Expand the monthly sales chart. | A numeric finding, a business implication and the incomplete-month caveat. |
| Evidence and limitations | Compare Hit@5 and mean Recall@5. | Popularity has the higher observed hit rate. Cosine recovers a larger average share of later products. |

## Save and troubleshoot

- **Save a new package** by selecting `EXPORT_PROJECT` in section 13 and running that cell. Download the current browser notebook separately with **File → Download → Download .ipynb**. Save both before disconnecting. The ZIP holds the notebook on the runtime disk.
- **Reopen the app** by rerunning section 12. This replaces the earlier server and checks readiness before displaying the link. For an expired runtime, rerun section 1 first.
- **Change the ZIP** by enabling `UPLOAD_AGAIN` in section 1 for one run. Turn it off afterwards. A new upload gets a fresh folder.
- **No link or blank tab** usually calls for reconnecting the runtime and rerunning section 12 in the same signed-in browser. If cookies are blocked, allow the Colab session in that browser or try a separate browser profile. Sections 8 and 10 also show predictions inside the notebook.
- **Missing or changed report** means the saved files are incomplete or inconsistent. Use the matching ZIP again or run sections 1–11 to regenerate and verify the files, then section 12.
- **Stop the app** with `STOP_APP` in the last cell. It stops only the app started by this notebook.

## Hand in the project

Include the project ZIP, executed notebook and a short recording of both app features. The PDF contains the timed script. The temporary Colab link cannot serve as a permanent submission URL. See README.md for the file map and the optional independent Streamlit launcher.
