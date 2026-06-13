#include "stdafx.h"
#include "common.h"
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/video/tracking.hpp>
#include <vector>
#include <algorithm>
#include <iostream>

using namespace std;
using namespace cv;

bool ENABLE_DEBUG_MODE = false;

struct PitchCandidate {
    vector<Point2f> corners;
    Rect            bounding;
    double          area;
    double          score;
};

struct SelectionWindowState {
    vector<PitchCandidate> candidates;
    Mat  baseFrame;
    int  selectedIndex = -1;
    int  hoverIndex = -1;
    bool isSelected = false;
};

struct PaintedLine {
    Rect bounds;
};

static vector<Point2f> sortCorners(vector<Point2f> pts) {
    sort(pts.begin(), pts.end(), [](const Point2f& a, const Point2f& b) { return a.y < b.y; });
    if (pts[0].x > pts[1].x) swap(pts[0], pts[1]);
    if (pts[2].x > pts[3].x) swap(pts[2], pts[3]);
    return { pts[0], pts[1], pts[3], pts[2] };
}

static bool hasPaintedEdge(const Mat& mask, Rect edgeRoi) {
    edgeRoi &= Rect(0, 0, mask.cols, mask.rows);
    if (edgeRoi.area() == 0) return false;
    int paintedPixels = countNonZero(mask(edgeRoi));
    int theoreticalLineLength = max(edgeRoi.width, edgeRoi.height);
    return ((double)paintedPixels / theoreticalLineLength) > 0.30;
}

// ─────────────────────────────────────────────────────────────────────────────
// PITCH DETECTION (Parallel Lines)
// ─────────────────────────────────────────────────────────────────────────────

vector<PitchCandidate> detectPitchCandidatesParallelLines(const Mat& frame, bool debug = false) {
    double frameArea = (double)frame.cols * frame.rows;

    Mat gray, blurred, binary;
    cvtColor(frame, gray, COLOR_BGR2GRAY);
    bilateralFilter(gray, blurred, 9, 75, 75);
    adaptiveThreshold(blurred, binary, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV, 31, 5);

    int lineLen = max(15, frame.cols / 60);
    Mat hMask, vMask;
    morphologyEx(binary, hMask, MORPH_OPEN, getStructuringElement(MORPH_RECT, Size(lineLen, 1)));
    morphologyEx(binary, vMask, MORPH_OPEN, getStructuringElement(MORPH_RECT, Size(1, lineLen)));

    int healSize = frame.cols / 20;
    morphologyEx(hMask, hMask, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(healSize, 1)));
    morphologyEx(vMask, vMask, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(1, healSize)));

    rectangle(hMask, Point(0, 0), Point(hMask.cols - 1, hMask.rows - 1), Scalar(0), 10);
    rectangle(vMask, Point(0, 0), Point(vMask.cols - 1, vMask.rows - 1), Scalar(0), 10);

    // ── DEBUG FEATURE: SHOW THE DETECTION MASK ──
    if (debug) {
        Mat debugMask;
        bitwise_or(hMask, vMask, debugMask);
        namedWindow("DEBUG: Pitch Mask", WINDOW_NORMAL);
        resizeWindow("DEBUG: Pitch Mask", 1280, 720);
        imshow("DEBUG: Pitch Mask", debugMask);
    }

    vector<vector<Point>> hContours, vContours;
    findContours(hMask, hContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    findContours(vMask, vContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    vector<PaintedLine> hLinesList, vLinesList;
    for (const auto& c : hContours) { Rect r = boundingRect(c); if (r.width > frame.cols * 0.10) hLinesList.push_back({ r }); }
    for (const auto& c : vContours) { Rect r = boundingRect(c); if (r.height > frame.rows * 0.10) vLinesList.push_back({ r }); }

    vector<PitchCandidate> results;
    int edgeThickness = 20;

    for (size_t i = 0; i < vLinesList.size(); i++) {
        for (size_t j = i + 1; j < vLinesList.size(); j++) {
            Rect l1 = vLinesList[i].bounds, l2 = vLinesList[j].bounds;
            int yOverlap = min(l1.y + l1.height, l2.y + l2.height) - max(l1.y, l2.y);
            if (yOverlap < max(l1.height, l2.height) * 0.80) continue;

            int x = min(l1.x, l2.x), y = min(l1.y, l2.y);
            int w = max(l1.x + l1.width, l2.x + l2.width) - x;
            int h = max(l1.y + l1.height, l2.y + l2.height) - y;
            Rect box(x, y, w, h);

            if (box.area() < frameArea * 0.10 || box.area() > frameArea * 0.40) continue;
            double aspectRatio = max(w, h) / (double)min(w, h);

            if (aspectRatio >= 1.4 && aspectRatio <= 2.3) {
                Rect topEdge(box.x, box.y - (edgeThickness / 2), box.width, edgeThickness);
                Rect bottomEdge(box.x, (box.y + box.height) - (edgeThickness / 2), box.width, edgeThickness);

                if (hasPaintedEdge(hMask, topEdge) && hasPaintedEdge(hMask, bottomEdge)) {
                    PitchCandidate cand; cand.bounding = box; cand.area = box.area();
                    cand.corners = { Point2f(box.x, box.y), Point2f(box.x + box.width, box.y), Point2f(box.x + box.width, box.y + box.height), Point2f(box.x, box.y + box.height) };
                    cand.score = 1.0 / (1.0 + abs(aspectRatio - 2.0));
                    results.push_back(cand);
                }
            }
        }
    }

    for (size_t i = 0; i < hLinesList.size(); i++) {
        for (size_t j = i + 1; j < hLinesList.size(); j++) {
            Rect l1 = hLinesList[i].bounds, l2 = hLinesList[j].bounds;
            int xOverlap = min(l1.x + l1.width, l2.x + l2.width) - max(l1.x, l2.x);
            if (xOverlap < max(l1.width, l2.width) * 0.80) continue;

            int x = min(l1.x, l2.x), y = min(l1.y, l2.y);
            int w = max(l1.x + l1.width, l2.x + l2.width) - x;
            int h = max(l1.y + l1.height, l2.y + l2.height) - y;
            Rect box(x, y, w, h);

            if (box.area() < frameArea * 0.10 || box.area() > frameArea * 0.40) continue;
            double aspectRatio = max(w, h) / (double)min(w, h);

            if (aspectRatio >= 1.4 && aspectRatio <= 2.3) {
                Rect leftEdge(box.x - (edgeThickness / 2), box.y, edgeThickness, box.height);
                Rect rightEdge((box.x + box.width) - (edgeThickness / 2), box.y, edgeThickness, box.height);

                if (hasPaintedEdge(vMask, leftEdge) && hasPaintedEdge(vMask, rightEdge)) {
                    PitchCandidate cand; cand.bounding = box; cand.area = box.area();
                    cand.corners = { Point2f(box.x, box.y), Point2f(box.x + box.width, box.y), Point2f(box.x + box.width, box.y + box.height), Point2f(box.x, box.y + box.height) };
                    cand.score = 1.0 / (1.0 + abs(aspectRatio - 2.0));
                    results.push_back(cand);
                }
            }
        }
    }

    vector<bool> keep(results.size(), true);
    for (int i = 0; i < (int)results.size(); i++) {
        if (!keep[i]) continue;
        for (int j = i + 1; j < (int)results.size(); j++) {
            if (!keep[j]) continue;
            Rect inter = results[i].bounding & results[j].bounding;
            double iou = inter.area() ? (double)inter.area() / (results[i].bounding.area() + results[j].bounding.area() - inter.area()) : 0.0;
            if (iou > 0.50) keep[results[i].score >= results[j].score ? j : i] = false;
        }
    }

    vector<PitchCandidate> filtered;
    for (int i = 0; i < (int)results.size(); i++) if (keep[i]) filtered.push_back(results[i]);
    sort(filtered.begin(), filtered.end(), [](const PitchCandidate& a, const PitchCandidate& b) { return a.area > b.area; });
    return filtered;
}

// UI CALLBACKS

static Scalar pitchColour(int idx) {
    static const Scalar pal[] = { Scalar(0,255,255), Scalar(255,128,0), Scalar(0,128,255), Scalar(255,0,255), Scalar(0,255,128), Scalar(128,0,255) };
    return pal[idx % 6];
}

static void drawCandidate(Mat& img, const PitchCandidate& c, int idx, bool highlighted) {
    Scalar col = highlighted ? Scalar(0, 255, 0) : pitchColour(idx);
    int thick = highlighted ? 5 : 3;
    for (int i = 0; i < 4; i++) line(img, c.corners[i], c.corners[(i + 1) % 4], col, thick);
    for (auto& pt : c.corners) circle(img, pt, 8, col, -1);
}

void onPitchSelectMouse(int event, int x, int y, int, void* userdata) {
    SelectionWindowState* s = (SelectionWindowState*)userdata;
    Point2f cursor((float)x, (float)y);
    int newHover = -1;
    for (int i = (int)s->candidates.size() - 1; i >= 0; i--) {
        vector<Point2f> poly(s->candidates[i].corners.begin(), s->candidates[i].corners.end());
        if (pointPolygonTest(poly, cursor, false) >= 0) { newHover = i; break; }
    }
    if (event == EVENT_LBUTTONDOWN && newHover >= 0) { s->selectedIndex = newHover; s->isSelected = true; }
    if (newHover != s->hoverIndex || event == EVENT_LBUTTONDOWN) {
        s->hoverIndex = newHover;
        Mat display = s->baseFrame.clone();
        for (int i = 0; i < (int)s->candidates.size(); i++) drawCandidate(display, s->candidates[i], i, i == s->hoverIndex || i == s->selectedIndex);
        putText(display, "STEP 1: Click the pitch to track", Point(15, 40), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);
        putText(display, "STEP 1: Click the pitch to track", Point(15, 40), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(255, 255, 255), 2);
        imshow("Setup", display);
    }
}

Point2f selectedPlayer(-1, -1);
void onPlayerClick(int event, int x, int y, int, void* userdata) {
    if (event == EVENT_LBUTTONDOWN) selectedPlayer = Point2f((float)x, (float)y);
}

// ─────────────────────────────────────────────────────────────────────────────
// POST-PROCESS HEATMAP TRACKER WITH CSRT
// ─────────────────────────────────────────────────────────────────────────────

void runHeatmapProject() {
    char fname[MAX_PATH];
    if (!openFileDlg(fname)) return;
    VideoCapture cap(fname);
    Mat referenceFrame;
    cap >> referenceFrame;

    vector<PitchCandidate> candidates = detectPitchCandidatesParallelLines(referenceFrame, ENABLE_DEBUG_MODE);
    if (candidates.empty()) 
    { 
        printf("No candidates found.\n"); 
        return; 
    }

    SelectionWindowState state; 
    state.candidates = candidates; 
    state.baseFrame = referenceFrame.clone();
    namedWindow("Setup", WINDOW_NORMAL); resizeWindow("Setup", 1280, 720);
    setMouseCallback("Setup", onPitchSelectMouse, &state);

    onPitchSelectMouse(EVENT_MOUSEMOVE, 0, 0, 0, &state);
    while (!state.isSelected) 
    { 
        if (waitKey(10) == 27) return; 
    }
    PitchCandidate finalPitch = candidates[state.selectedIndex];

    setMouseCallback("Setup", onPlayerClick, NULL);
    Mat display = referenceFrame.clone();
    drawCandidate(display, finalPitch, 0, true);
    putText(display, "STEP 2: Click exactly on the PLAYER to track", Point(15, 40), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 4);
    putText(display, "STEP 2: Click exactly on the PLAYER to track", Point(15, 40), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 255), 2);
    imshow("Setup", display);
    while (selectedPlayer.x == -1) 
    { 
        if (waitKey(10) == 27) return; 
    }
    destroyWindow("Setup");

    // ── INITIALIZE PROXY SCALED TRACKER ──
    Rect playerBox(selectedPlayer.x - 15, selectedPlayer.y - 15, 30, 30);
    playerBox &= Rect(0, 0, referenceFrame.cols, referenceFrame.rows);

    float trackScale = 0.4f;
    Mat smallRef;
    resize(referenceFrame, smallRef, Size(), trackScale, trackScale);

    Rect smallBox(
        (int)(playerBox.x * trackScale),
        (int)(playerBox.y * trackScale),
        (int)(playerBox.width * trackScale),
        (int)(playerBox.height * trackScale)
    );

    Ptr<Tracker> tracker = TrackerMIL::create();
    tracker->init(smallRef, smallBox);

    // Setup Grid
    double pWidth = norm(finalPitch.corners[0] - finalPitch.corners[1]);
    double pHeight = norm(finalPitch.corners[0] - finalPitch.corners[3]);
    int maxCells = 25;
    int GRID_COLS = (pWidth > pHeight) ? maxCells : max(1, (int)(maxCells * (pWidth / pHeight)));
    int GRID_ROWS = (pHeight > pWidth) ? maxCells : max(1, (int)(maxCells * (pHeight / pWidth)));

    Mat heatmapData = Mat::zeros(GRID_ROWS, GRID_COLS, CV_32F);
    float maxHeat = 1.0f;

    vector<Point2f> normalizedGridPts = { Point2f(0, 0), Point2f(GRID_COLS, 0), Point2f(GRID_COLS, GRID_ROWS), Point2f(0, GRID_ROWS) };
    Mat H = getPerspectiveTransform(finalPitch.corners, normalizedGridPts);
    Mat H_inv = H.inv(); // Pre-calculate for both debug and rendering

    if (ENABLE_DEBUG_MODE) {
        Mat gridDebugDisplay = referenceFrame.clone();
        for (int row = 0; row < GRID_ROWS; row++) {
            for (int col = 0; col < GRID_COLS; col++) {
                vector<Point2f> cellNorm = { Point2f(col, row), Point2f(col + 1, row), Point2f(col + 1, row + 1), Point2f(col, row + 1) };
                vector<Point2f> cellFrame;
                perspectiveTransform(cellNorm, cellFrame, H_inv);

                vector<Point> poly;
                for (auto& p : cellFrame) poly.push_back(Point(p.x, p.y));

                polylines(gridDebugDisplay, poly, true, Scalar(255, 255, 255), 2);
            }
        }
        namedWindow("DEBUG: Grid Preview", WINDOW_NORMAL);
        resizeWindow("DEBUG: Grid Preview", 1280, 720);
        putText(gridDebugDisplay, "DEBUG: Grid Preview (Press any key to begin tracking)", Point(30, 60), FONT_HERSHEY_DUPLEX, 1.0, Scalar(0, 0, 0), 4);
        putText(gridDebugDisplay, "DEBUG: Grid Preview (Press any key to begin tracking)", Point(30, 60), FONT_HERSHEY_DUPLEX, 1.0, Scalar(0, 255, 255), 2);
        imshow("DEBUG: Grid Preview", gridDebugDisplay);

        waitKey(0); // Pause so you can inspect the grid
        destroyWindow("DEBUG: Grid Preview");
        destroyWindow("DEBUG: Pitch Mask"); // Clean up the mask window as well
    }

    namedWindow("Tracking Player...", WINDOW_NORMAL); resizeWindow("Tracking Player...", 1280, 720);
    Mat frame, smallFrame;

    // 5. Active Tracking Loop
    while (cap.read(frame)) {

        resize(frame, smallFrame, Size(), trackScale, trackScale);

        bool ok = tracker->update(smallFrame, smallBox);

        if (ok) {
            playerBox.x = smallBox.x / trackScale;
            playerBox.y = smallBox.y / trackScale;
            playerBox.width = smallBox.width / trackScale;
            playerBox.height = smallBox.height / trackScale;

            Point2f centerPt(playerBox.x + playerBox.width / 2.0f, playerBox.y + playerBox.height / 2.0f);

            vector<Point2f> src = { centerPt }, dst;
            perspectiveTransform(src, dst, H);
            int c = floor(dst[0].x), r = floor(dst[0].y);

            if (c >= 0 && c < GRID_COLS && r >= 0 && r < GRID_ROWS) {
                heatmapData.at<float>(r, c) += 1.0f;
                if (heatmapData.at<float>(r, c) > maxHeat) maxHeat = heatmapData.at<float>(r, c);
            }

            rectangle(frame, playerBox, Scalar(255, 0, 0), 2);
        }
        else {
            putText(frame, "Tracking Lost!", Point(20, 80), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 255), 3);
        }

        imshow("Tracking Player...", frame);
        if (waitKey(1) == 27) break;
    }

    destroyWindow("Tracking Player...");

    // 6. Post-Process Rendering
    Mat finalDisplay = referenceFrame.clone();
    Mat heatOverlay = Mat::zeros(finalDisplay.size(), CV_8UC3);

    for (int row = 0; row < GRID_ROWS; row++) {
        for (int col = 0; col < GRID_COLS; col++) {
            vector<Point2f> cellNorm = { Point2f(col, row), Point2f(col + 1, row), Point2f(col + 1, row + 1), Point2f(col, row + 1) };
            vector<Point2f> cellFrame;
            perspectiveTransform(cellNorm, cellFrame, H_inv);

            vector<Point> poly;
            for (auto& p : cellFrame) poly.push_back(Point(p.x, p.y));

            float heat = heatmapData.at<float>(row, col);
            if (heat > 0) {
                int redIntensity = (int)(255.0f * (heat / maxHeat));
                fillConvexPoly(heatOverlay, poly, Scalar(0, 50, redIntensity));
            }
        }
    }

    addWeighted(finalDisplay, 1.0, heatOverlay, 0.6, 0.0, finalDisplay);

    namedWindow("Final Heatmap Result", WINDOW_NORMAL); resizeWindow("Final Heatmap Result", 1280, 720);
    putText(finalDisplay, "FINAL HEATMAP - Press ESC to close", Point(30, 60), FONT_HERSHEY_DUPLEX, 1.5, Scalar(0, 0, 0), 8);
    putText(finalDisplay, "FINAL HEATMAP - Press ESC to close", Point(30, 60), FONT_HERSHEY_DUPLEX, 1.5, Scalar(255, 255, 255), 2);
    imshow("Final Heatmap Result", finalDisplay);

    while (waitKey(0) != 27) {}
}

int main() { runHeatmapProject(); return 0; }