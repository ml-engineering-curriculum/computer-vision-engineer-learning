# exercise-03: Szeliski and Forsyth & Ponce Foundations Refresh

**Estimated effort:** 2 hours.

## Objective

Refresh the classical-CV vocabulary from Szeliski (2nd ed., 2022) chapters 1–4 and Forsyth & Ponce part I–III. The format is a focused, time-boxed reading plan plus a short-answer refresher. The point is not to read these books cover-to-cover — the point is to *verify* that the vocabulary chapter 05 of this module invokes is sitting inside your head and not just on your shelf.

## Prerequisites

- Chapter 05 of this module ([`../05-classical-cv-vocabulary-refresh.md`](../05-classical-cv-vocabulary-refresh.md)).
- Access to [Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., 2022 (free PDF)](https://szeliski.org/Book/).
- Access to Forsyth & Ponce, *Computer Vision: A Modern Approach*, 2nd ed., 2012 — borrow / institutional library / purchase as appropriate.
- A Python environment with OpenCV installed (`pip install opencv-python`).

## Problem statement

Complete three parts:

### Part 1 — focused reading (~60 min)

Read, with intent, the following sections. "With intent" means: close the laptop, take notes, and answer the end-of-section questions in your own words. Fast skim-reading does not count.

- **Szeliski 2nd ed. ch. 1** — Introduction. Scan quickly; the book-wide map matters more than the specifics. Note the chapter-to-chapter dependency graph on the first few pages.
- **Szeliski 2nd ed. ch. 2** — Image formation. Read closely: the geometric model, the photometric model, the digital-camera pipeline, calibration. This is the core prerequisite for chapters 03 and 05 of this module.
- **Szeliski 2nd ed. ch. 3** — Image processing. Read closely: linear filtering and convolution, non-linear filtering, pyramids, edge detection, morphology. This grounds the vocabulary chapter 05 invokes.
- **Szeliski 2nd ed. ch. 4** — Model fitting and optimization. Scan: least squares, robust estimation, RANSAC, iterative refinement. You will use RANSAC again in `mod-104`.
- **Forsyth & Ponce part I** — "Image formation": complementary treatment of radiometry, colour, and sensors. Read whichever chapters you found thin in Szeliski.
- **Forsyth & Ponce ch. 5** — Local image features (or the closest chapter in your edition on SIFT-family descriptors). Pairs with the classical-features section of chapter 05.

### Part 2 — short-answer refresher (~45 min)

Answer the following in your own words, without looking at your notes. Aim for 2–5 sentences each; if you cannot answer a question in that length, go back and re-read.

1. State the pinhole camera equation and identify what each symbol in the intrinsic matrix `K` represents.
2. Describe the Brown–Conrady distortion model and name one situation in which it is inadequate (pointing you toward a different model).
3. Name and briefly explain each stage of a modern digital-camera ISP from the raw Bayer pixels through to the final sRGB image.
4. Give the mathematical definition of a 2D linear convolution, and describe why convolution is translation-equivariant.
5. Describe the Canny edge-detection pipeline from smoothing through hysteresis thresholding, in four or fewer sentences.
6. Explain why image pyramids exist and give two concrete examples of modern architectures that inherit the idea.
7. Name three classical keypoint detector + descriptor combinations (one patented-at-origin, one binary, one still in common SLAM use) and summarise their differences.
8. Describe the RANSAC algorithm in your own words and identify the two most important parameters a practitioner tunes.
9. Define rigid, similarity, affine, and projective 2D transformations by what each one preserves.
10. Describe a situation in which the colour space choice (RGB vs HSV vs YCbCr vs Lab) materially changes the downstream analytics outcome.

### Part 3 — code refresher (~30 min)

Write a tiny OpenCV-based script that exercises the vocabulary. Ship a single Python file (`foundations_refresh.py`, local only — do **not** commit to the solutions repo) that does all of the following, each as its own function:

- Load an image (any image you choose; include it alongside the script).
- Convert the image between RGB, grayscale, HSV, and YCbCr.
- Apply a 5×5 Gaussian blur, a Sobel gradient (x + y), and a Laplacian. Save each result.
- Detect ORB keypoints and draw them on the image. Save the result.
- Run the Canny edge detector with two different hysteresis threshold pairs and save both. Explain in a comment what changed and why.
- Perform a camera calibration using the chessboard pattern from the [OpenCV sample images](https://github.com/opencv/opencv/tree/4.x/samples/data) (or your own photographed checkerboard). Print the intrinsic matrix `K` and the reprojection error. Comment on whether the error is acceptable (< 0.5 px typical).

## Requirements

- Read the Szeliski + Forsyth & Ponce sections listed above. Reading only is not sufficient — take notes.
- Answer all ten short-answer questions in writing, in your own words.
- Ship the Python script and its outputs. The script does not need to be production-grade — it needs to be yours, not copied.

## Starter guidance

- You are not required to memorise the derivations. You are required to be able to *recognise and reproduce* the vocabulary when a paper or a review-meeting discussion invokes it.
- If a question in part 2 is hard, go back to the specific section in part 1. Do not skip and pretend.
- For the calibration step in part 3, if you cannot capture your own checkerboard images, use the OpenCV sample calibration data or the [Kalibr sample bags](https://github.com/ethz-asl/kalibr/wiki/downloads). The point is to get `cv2.calibrateCamera` running once in your terminal.
- Keep a short "I still don't understand" list as you read. Bring the top one or two items to a peer or mentor; the gap-closure conversation is one of the most leveraged uses of reading time.

## Acceptance criteria

The exercise is complete when:

- All short-answer questions are answered in writing, in your own words. (Self-grade: compare to Szeliski / Forsyth & Ponce after writing; if any answer is wrong, rewrite it.)
- The Python script runs end-to-end on your machine, producing the six expected output artefacts (converted colour spaces, blur / Sobel / Laplacian, ORB keypoints, two Canny outputs, calibration printout).
- The calibration reprojection error is reported and discussed (even if it is high — the point is to notice and explain).
- You have a note or paragraph identifying the one classical topic you still find weakest, and a one-sentence plan for shoring it up (read-again, ask-mentor, do-another-exercise).

## Stretch goals

- Read Szeliski ch. 7 — "Feature detection and matching" — and extend the ORB demo with SIFT and SuperPoint ([SuperPoint PyTorch weights](https://github.com/magicleap/SuperPointPretrainedNetwork) are publicly released). Compare keypoint density, repeatability under rotation, and matching performance.
- Read Forsyth & Ponce ch. 7 ("Linear filters") and implement one non-linear filter (bilateral or non-local means) from scratch in NumPy, then verify your implementation matches OpenCV's.
- Read [Zhang 2000 — "A Flexible New Technique for Camera Calibration"](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/) end-to-end and write a two-paragraph summary of the method underneath `cv2.calibrateCamera`.
- Write a short glossary of the ~20 terms you re-encountered during this refresh, in your own words, and save it somewhere you will actually re-read. (The returns on this glossary compound hilariously fast.)
