#include "logging.h"
#include "ocr_engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace
{

struct CharacterROI
{
    cv::Rect line_roi;
    cv::RotatedRect image_rrect;
    std::vector<cv::Point2f> image_points;
    std::vector<cv::Point2f> image_contour;
};

cv::Mat MakeBinary(const cv::Mat &image)
{
    cv::Mat gray;
    if (image.channels() == 1)
    {
        gray = image;
    }
    else if (image.channels() == 3)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    else if (image.channels() == 4)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }
    else
    {
        std::vector<cv::Mat> channels;
        cv::split(image, channels);
        gray = channels.front();
    }

    cv::Mat bin;
    cv::threshold(gray, bin, 40.0, 255.0, cv::THRESH_BINARY);
    return bin;
}

std::vector<cv::Point2f> ToPoint2f(const std::vector<cv::Point> &points)
{
    std::vector<cv::Point2f> out;
    out.reserve(points.size());
    for (const auto &point : points)
        out.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
    return out;
}

float PointDistance(const cv::Point2f &a, const cv::Point2f &b)
{
    return static_cast<float>(cv::norm(a - b));
}

bool BuildLineWarp(const std::vector<cv::Point> &box_points,
    cv::Mat &image_to_line, cv::Mat &line_to_image, cv::Size &line_size)
{
    if (box_points.size() != 4)
        return false;

    const std::vector<cv::Point2f> src = ToPoint2f(box_points);
    const int width = std::max(1, cvRound(std::max(
        PointDistance(src[0], src[1]), PointDistance(src[3], src[2]))));
    const int height = std::max(1, cvRound(std::max(
        PointDistance(src[0], src[3]), PointDistance(src[1], src[2]))));

    if (width < 2 || height < 2)
        return false;

    line_size = cv::Size(width, height);
    const std::vector<cv::Point2f> dst = {
        cv::Point2f(0.0f, 0.0f),
        cv::Point2f(static_cast<float>(width - 1), 0.0f),
        cv::Point2f(static_cast<float>(width - 1), static_cast<float>(height - 1)),
        cv::Point2f(0.0f, static_cast<float>(height - 1))
    };

    image_to_line = cv::getPerspectiveTransform(src, dst);
    line_to_image = cv::getPerspectiveTransform(dst, src);
    return true;
}

cv::Rect AddPadding(const cv::Rect &rect, const cv::Size &bounds, const int padding)
{
    const int x0 = std::max(0, rect.x - padding);
    const int y0 = std::max(0, rect.y - padding);
    const int x1 = std::min(bounds.width, rect.x + rect.width + padding);
    const int y1 = std::min(bounds.height, rect.y + rect.height + padding);
    return cv::Rect(x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0));
}

std::vector<cv::Point2f> RotatedRectPoints(const cv::RotatedRect &rrect)
{
    cv::Point2f points[4];
    rrect.points(points);
    return std::vector<cv::Point2f>(points, points + 4);
}

void DrawPolygon(cv::Mat &image, const std::vector<cv::Point2f> &points,
    const cv::Scalar &color, const int thickness)
{
    std::vector<cv::Point> int_points;
    int_points.reserve(points.size());
    for (const auto &point : points)
        int_points.emplace_back(cvRound(point.x), cvRound(point.y));
    cv::polylines(image, int_points, true, color, thickness, cv::LINE_AA);
}

std::vector<std::string> SplitUtf8(const std::string &text)
{
    std::vector<std::string> chars;
    for (size_t i = 0; i < text.size();)
    {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0)
            len = 2;
        else if ((c & 0xF0) == 0xE0)
            len = 3;
        else if ((c & 0xF8) == 0xF0)
            len = 4;

        if (i + len > text.size())
            len = 1;
        chars.emplace_back(text.substr(i, len));
        i += len;
    }
    return chars;
}

std::vector<std::string> RemoveWhitespaceLabels(const std::vector<std::string> &labels)
{
    std::vector<std::string> out;
    out.reserve(labels.size());
    for (const auto &label : labels)
    {
        if (label.size() == 1 &&
            std::isspace(static_cast<unsigned char>(label.front())) != 0)
        {
            continue;
        }
        out.emplace_back(label);
    }
    return out;
}

std::vector<CharacterROI> FindCharacterROIs(const cv::Mat &line_bin,
    const cv::Mat &line_to_image)
{
    std::vector<std::vector<cv::Point>> contours;
    cv::Mat contour_image = line_bin.clone();
    cv::findContours(contour_image, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const double image_area = static_cast<double>(line_bin.cols) * line_bin.rows;
    const double min_area = std::max(8.0, image_area * 0.0003);
    const int min_height = std::max(3, line_bin.rows / 6);
    const int min_width = std::max(2, line_bin.rows / 80);

    std::vector<CharacterROI> chars;
    for (const auto &contour : contours)
    {
        const double area = cv::contourArea(contour);
        const cv::Rect roi = cv::boundingRect(contour);
        if (area < min_area || roi.height < min_height || roi.width < min_width)
            continue;

        std::vector<cv::Point2f> contour_points;
        contour_points.reserve(contour.size());
        for (const auto &point : contour)
            contour_points.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));

        std::vector<cv::Point2f> image_contour;
        cv::perspectiveTransform(contour_points, image_contour, line_to_image);

        CharacterROI ch;
        ch.line_roi = AddPadding(roi, line_bin.size(), 2);
        ch.image_rrect = cv::minAreaRect(image_contour);
        ch.image_points = RotatedRectPoints(ch.image_rrect);
        ch.image_contour = std::move(image_contour);
        chars.emplace_back(std::move(ch));
    }

    std::sort(chars.begin(), chars.end(),
        [](const CharacterROI &a, const CharacterROI &b)
        {
            return a.line_roi.x < b.line_roi.x;
        });

    return chars;
}

void SaveCharacterROIs(const cv::Mat &image, const cv::Mat &bin,
    const std::vector<OCR::OCRResult> &ocr_results)
{
    std::filesystem::create_directories("./check/chars");

    cv::Mat vis = image.clone();
    for (size_t line_index = 0; line_index < ocr_results.size(); ++line_index)
    {
        const auto &result = ocr_results[line_index];

        cv::Mat image_to_line;
        cv::Mat line_to_image;
        cv::Size line_size;
        if (!BuildLineWarp(result.box.points, image_to_line, line_to_image, line_size))
            continue;

        cv::Mat line_bin;
        cv::Mat line_image;
        cv::warpPerspective(bin, line_bin, image_to_line, line_size,
            cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
        cv::warpPerspective(image, line_image, image_to_line, line_size,
            cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

        std::vector<CharacterROI> chars = FindCharacterROIs(line_bin, line_to_image);
        std::vector<std::string> labels = RemoveWhitespaceLabels(SplitUtf8(result.line.text));
        if (result.angle.is_rot)
            std::reverse(labels.begin(), labels.end());

        for (const auto &point : result.box.points)
            cv::circle(vis, point, 3, cv::Scalar(255, 0, 0), -1, cv::LINE_AA);
        cv::polylines(vis, result.box.points, true, cv::Scalar(255, 0, 0), 2, cv::LINE_AA);

        for (size_t char_index = 0; char_index < chars.size(); ++char_index)
        {
            const CharacterROI &ch = chars[char_index];
            const std::string label = char_index < labels.size() ? labels[char_index] : std::string();
            const std::string prefix = "./check/chars/line_" + std::to_string(line_index) +
                "_char_" + std::to_string(char_index);

            cv::imwrite(prefix + ".png", line_image(ch.line_roi));
            cv::imwrite(prefix + "_bin.png", line_bin(ch.line_roi));

            DrawPolygon(vis, ch.image_points, cv::Scalar(0, 255, 0), 2);
            DrawPolygon(vis, ch.image_contour, cv::Scalar(0, 0, 255), 2);
            const std::string draw_text = !label.empty() ? label : std::to_string(char_index);
            const cv::Point text_pos(
                cvRound(ch.image_rrect.center.x),
                cvRound(ch.image_rrect.center.y));
            cv::putText(vis, draw_text, text_pos,
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);

            PLOGI.printf(
                "Char line=%zu index=%zu label='%s' roi=(x:%d y:%d w:%d h:%d) "
                "rotated_rect=(cx:%.1f cy:%.1f w:%.1f h:%.1f angle:%.1f)",
                line_index, char_index, label.c_str(),
                ch.line_roi.x, ch.line_roi.y, ch.line_roi.width, ch.line_roi.height,
                ch.image_rrect.center.x, ch.image_rrect.center.y,
                ch.image_rrect.size.width, ch.image_rrect.size.height,
                ch.image_rrect.angle);
        }

        PLOGI << "Detected " << chars.size() << " character ROI(s) for line "
              << line_index << " text='" << result.line.text << "'";
    }

    cv::imwrite("./check/chars.jpg", vis);
}

}   // namespace


int main(int argc, char *argv[])
{
    // initialize logger
    static plog::ConsoleAppender<plog::MyFormatter> console_appender;
    // use plog::debug instead of plog::info for more detailed output
    plog::init(plog::info, &console_appender);

    const std::string config_path = argc > 1
        ? argv[1]
        : "/Users/pi/Desktop/CMake/test_pp_ocr6/config.json";
    const std::string image_path = argc > 2
        ? argv[2]
        : "/Users/pi/Desktop/CH_Projects/deng0610/Image_20260610154052415.bmp";

    // create ocr
    OCR::OCREngine ocr;
    if (!ocr.Initialize(config_path))
        return -1;

    // load image
    cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR_BGR);
    if (image.empty())
        return -1;

    auto ocr_results = ocr.Run(image);

    PLOGI << "[Text]";
    for (const auto &res : ocr_results)
    {
        PLOGI << res.line.text;
    }

    std::filesystem::create_directories("./check");
    cv::Mat bin = MakeBinary(image);
    cv::imwrite("./check/bin.png", bin);
    SaveCharacterROIs(image, bin, ocr_results);

    return 0;
}
