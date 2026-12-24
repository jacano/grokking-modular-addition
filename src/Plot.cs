// Reads the run CSV and writes the figures as SVG. A chart has to come from the
// data behind it, so the generator lives next to the training run that writes the CSV,
// and the two cannot drift apart.

using System.Globalization;
using System.Text;

namespace Grokking;

public sealed class Row
{
    public double Step, TrainLoss, TrainAcc, TestLoss, TestAcc, ParamSize, ReversedAcc, NewLoss, NewAcc;
}

internal sealed class Series
{
    public required string Label;
    public required string Color;
    public required List<(double X, double Y)> Points;
    public int Axis; // 0 = left, 1 = right
    public double Width = 2.6;
}

internal sealed class RightAxis
{
    public required string Label;
    public required double Min;
    public required double Max;
    public required double[] Ticks;
    public required string Color;
}

public static class Plot
{
    private const string AxisColor = "#94a3b8";
    private const string TextColor = "#64748b";
    private const string GridColor = "#e2e8f0";

    public static List<Row> ReadCsv(string path)
    {
        List<Row> rows = [];
        foreach (string line in File.ReadLines(path).Skip(1))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            string[] parts = line.Split(',');
            if (parts.Length < 9) continue;
            rows.Add(new Row
            {
                Step = Num(parts[0]),
                TrainLoss = Num(parts[1]),
                TrainAcc = Num(parts[2]),
                TestLoss = Num(parts[3]),
                TestAcc = Num(parts[4]),
                ParamSize = Num(parts[5]),
                ReversedAcc = Num(parts[6]),
                NewLoss = Num(parts[7]),
                NewAcc = Num(parts[8]),
            });
        }
        return rows;
    }

    private static double Num(string text) =>
        double.Parse(text, NumberStyles.Float, CultureInfo.InvariantCulture);

    private static string F(double value, int decimals) =>
        value.ToString("F" + decimals, CultureInfo.InvariantCulture);

    /// <summary>The frame every figure starts with: a white card and a title.</summary>
    private static StringBuilder Canvas(string title, int height = 460, int left = 78)
    {
        StringBuilder svg = new();
        svg.Append($"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"900\" height=\"{height}\" viewBox=\"0 0 900 {height}\" font-family=\"ui-sans-serif,system-ui,Segoe UI,Helvetica,Arial,sans-serif\">\n");
        // A white card behind the chart, so the figure reads the same on a dark page.
        svg.Append($"<rect width=\"900\" height=\"{height}\" fill=\"#ffffff\"/>\n");
        svg.Append($"<text x=\"{left}\" y=\"26\" font-size=\"17\" font-weight=\"600\" fill=\"{TextColor}\">{title}</text>\n");
        return svg;
    }

    public static void WriteFigures(string csvPath, string directory)
    {
        List<Row> rows = ReadCsv(csvPath);
        if (rows.Count == 0) return;
        Directory.CreateDirectory(directory);
        double last = rows[^1].Step;
        const string xLabel = "training step";

        // 1. The cliff: accuracy on the training sums, on the unseen sums whose reverse
        //    was trained, and on the sums that are new in both orders.
        string accuracy = Chart(
            "Accuracy on training, reversed and new sums",
            xLabel,
            "exact-match accuracy",
            last, -0.02, 1.05,
            [0.0, 0.25, 0.5, 0.75, 1.0],
            v => F(v * 100.0, 0) + "%",
            [
                new Series { Label = "training sums", Color = "#2563eb", Points = rows.Select(r => (r.Step, r.TrainAcc)).ToList() },
                new Series { Label = "reversed sums", Color = "#f59e0b", Points = rows.Select(r => (r.Step, r.ReversedAcc)).ToList() },
                new Series { Label = "new sums", Color = "#dc2626", Width = 3.4, Points = rows.Select(r => (r.Step, r.NewAcc)).ToList() },
            ],
            null,
            rows.FirstOrDefault(r => r.NewAcc >= 0.5)?.Step ?? last * 0.15);
        File.WriteAllText(Path.Combine(directory, "grokking-cliff.svg"), accuracy);

        // 2. What is happening underneath: the loss on the answer, log scale.
        //    The loss on the new sums climbs above the training loss and stays there for
        //    thousands of steps, so the top of the axis follows the data.
        static double Log10(double v) => Math.Log10(Math.Max(v, 1e-4));
        double worst = rows.Max(r => Math.Max(r.TrainLoss, r.NewLoss));
        double ceiling = new[] { 10.0, 20.0, 30.0, 50.0, 100.0, 300.0 }.FirstOrDefault(c => c >= worst, 300.0);
        string loss = Chart(
            "The training loss falls while the loss on the new sums climbs",
            xLabel,
            "loss on the answer (log scale)",
            last, Log10(0.01), Log10(ceiling),
            [Log10(0.01), Log10(0.1), Log10(1.0), Log10(10.0)],
            v => { double value = Math.Pow(10.0, v); return value >= 1.0 ? F(value, 0) : F(value, 2); },
            [
                new Series { Label = "training sums", Color = "#2563eb", Points = rows.Select(r => (r.Step, Log10(r.TrainLoss))).ToList() },
                new Series { Label = "new sums", Color = "#dc2626", Points = rows.Select(r => (r.Step, Log10(r.NewLoss))).ToList() },
            ],
            null,
            null);
        File.WriteAllText(Path.Combine(directory, "grokking-loss.svg"), loss);

        // 3. The pressure: the size of the weights and the accuracy on the new sums,
        //    each on its own axis.
        double maxSize = Math.Ceiling(rows.Max(r => r.ParamSize) * 1.05 / 5.0) * 5.0;
        string size = Chart(
            "Weight decay shrinks the weights as the rule appears",
            xLabel,
            "size of the weights",
            last, 0.0, maxSize,
            [0.0, maxSize / 4.0, maxSize / 2.0, maxSize * 3.0 / 4.0, maxSize],
            v => F(v, 1),
            [
                new Series { Label = "size of the weights", Color = "#2563eb", Points = rows.Select(r => (r.Step, r.ParamSize)).ToList() },
                new Series { Label = "new sums", Color = "#dc2626", Points = rows.Select(r => (r.Step, r.NewAcc)).ToList(), Axis = 1 },
            ],
            new RightAxis
            {
                Label = "accuracy on the new sums",
                Min = 0.0,
                Max = 1.0,
                Ticks = [0.0, 0.25, 0.5, 0.75, 1.0],
                Color = "#dc2626",
            },
            null);
        File.WriteAllText(Path.Combine(directory, "grokking-norm.svg"), size);
    }

    /// <summary>
    /// One bar per answer the model could give, from the chances --explain computed.
    ///
    /// A model does not answer a question, it spreads a chance over the options.
    /// The bar for the correct answer is the number in the article, and the whole
    /// picture is what changes between the memorized model and the model that
    /// found the rule. The vertical axis is fixed at 0 to 1 so that two of these
    /// figures can be read against each other.
    /// </summary>
    public static void WriteDistribution(double[] probs, int answer, string title, string outPath)
    {
        if (probs.Length == 0) return;
        const double width = 900.0, height = 460.0;
        const double marginLeft = 78.0, marginTop = 46.0, marginRight = 24.0, marginBottom = 62.0;
        double plotWidth = width - marginLeft - marginRight;
        double plotHeight = height - marginTop - marginBottom;
        double barWidth = plotWidth / probs.Length;
        double baseline = marginTop + plotHeight;
        double Sy(double y) => marginTop + plotHeight * (1.0 - Math.Clamp(y, 0.0, 1.0));

        StringBuilder svg = Canvas(title);
        foreach (double tick in new[] { 0.0, 0.25, 0.5, 0.75, 1.0 })
        {
            double y = Sy(tick);
            svg.Append($"<line x1=\"{F(marginLeft, 1)}\" y1=\"{F(y, 1)}\" x2=\"{F(marginLeft + plotWidth, 1)}\" y2=\"{F(y, 1)}\" stroke=\"{GridColor}\" stroke-width=\"1\"/>\n");
            svg.Append($"<text x=\"{F(marginLeft - 10.0, 1)}\" y=\"{F(y + 4.5, 1)}\" font-size=\"13\" fill=\"{TextColor}\" text-anchor=\"end\">{F(tick * 100.0, 0)}%</text>\n");
        }

        for (int token = 0; token < probs.Length; token++)
        {
            double x = marginLeft + token * barWidth;
            double y = Sy(probs[token]);
            string colour = token == answer ? "#2563eb" : "#cbd5e1";
            svg.Append($"<rect x=\"{F(x + 1.0, 1)}\" y=\"{F(y, 1)}\" width=\"{F(barWidth - 2.0, 1)}\" height=\"{F(baseline - y, 1)}\" fill=\"{colour}\"/>\n");
        }

        // The tallest bar gets its number, because that is the answer the model gives.
        int tallest = Array.IndexOf(probs, probs.Max());
        double tallestX = marginLeft + tallest * barWidth + barWidth / 2.0;
        svg.Append($"<text x=\"{F(tallestX, 1)}\" y=\"{F(Sy(probs[tallest]) - 8.0, 1)}\" font-size=\"13\" font-weight=\"600\" fill=\"#0f172a\" text-anchor=\"middle\">{F(probs[tallest] * 100.0, 0)}%</text>\n");

        svg.Append($"<line x1=\"{F(marginLeft, 1)}\" y1=\"{F(baseline, 1)}\" x2=\"{F(marginLeft + plotWidth, 1)}\" y2=\"{F(baseline, 1)}\" stroke=\"{AxisColor}\" stroke-width=\"1.5\"/>\n");
        for (int token = 0; token < probs.Length; token += 10)
        {
            double x = marginLeft + token * barWidth + barWidth / 2.0;
            svg.Append($"<text x=\"{F(x, 1)}\" y=\"{F(baseline + 20.0, 1)}\" font-size=\"13\" fill=\"{TextColor}\" text-anchor=\"middle\">{token}</text>\n");
        }
        svg.Append($"<text x=\"{F(marginLeft + plotWidth / 2.0, 1)}\" y=\"{F(height - 12.0, 1)}\" font-size=\"13\" fill=\"{TextColor}\" text-anchor=\"middle\">the answer the model is considering</text>\n");

        double legendY = marginTop + 14.0;
        svg.Append($"<rect x=\"{F(marginLeft + 12.0, 1)}\" y=\"{F(legendY - 9.0, 1)}\" width=\"12\" height=\"12\" fill=\"#2563eb\"/>\n");
        svg.Append($"<text x=\"{F(marginLeft + 30.0, 1)}\" y=\"{F(legendY, 1)}\" font-size=\"13\" fill=\"{TextColor}\">the right answer, {answer}</text>\n");

        svg.Append("</svg>\n");
        File.WriteAllText(outPath, svg.ToString());
    }

    /// <summary>The two figures of the inside: the sums it gets right, and where it keeps the numbers.</summary>
    public static void WriteInside(string sumsPath, string numbersPath, string directory)
    {
        if (File.Exists(sumsPath)) File.WriteAllText(Path.Combine(directory, "grokking-sums.svg"), Sums(sumsPath));
        if (File.Exists(numbersPath)) File.WriteAllText(Path.Combine(directory, "grokking-circle.svg"), Numbers(numbersPath));
    }

    /// <summary>All the sums as a square of 53 by 53, once per step of the CSV.</summary>
    private static string Sums(string path)
    {
        const int n = Program.Modulus, cell = 5, gap = 22, left = 30, top = 92;
        string[][] rows = [.. File.ReadLines(path).Select(line => line.Split(','))];
        string[] steps = [.. rows[0].Skip(3).Select(name => name["right_".Length..])];
        // The colour of the cells: studied in one order or the other, new and right, new and wrong.
        (string Colour, string Label)[] groups =
            [("#cbd5e1", "studied, in this order or the other"), ("#1d4ed8", "new, right answer"), ("#fca5a5", "new, wrong answer")];

        StringBuilder svg = Canvas("Every sum from 0 + 0 to 52 + 52, at 3 moments of the training", 400, left);
        double legendX = left;
        foreach ((string colour, string label) in groups)
        {
            svg.Append($"<rect x=\"{F(legendX, 0)}\" y=\"40\" width=\"12\" height=\"12\" fill=\"{colour}\"/>\n");
            svg.Append($"<text x=\"{F(legendX + 18, 0)}\" y=\"51\" font-size=\"13\" fill=\"{TextColor}\">{label}</text>\n");
            legendX += 50 + label.Length * 6.6;
        }
        for (int panel = 0; panel < steps.Length; panel++)
        {
            int x0 = left + panel * (n * cell + gap);
            int group(int a, int b)
            {
                string[] row = rows[1 + a * n + b];
                return row[2] != "new" ? 0 : row[3 + panel] == "1" ? 1 : 2;
            }
            int fresh = rows.Skip(1).Count(row => row[2] == "new");
            int right = rows.Skip(1).Count(row => row[2] == "new" && row[3 + panel] == "1");
            string step = int.Parse(steps[panel], CultureInfo.InvariantCulture).ToString("N0", CultureInfo.InvariantCulture);
            svg.Append($"<text x=\"{x0}\" y=\"{top - 12}\" font-size=\"14\" font-weight=\"600\" fill=\"#0f172a\">step {step}: {F(100.0 * right / fresh, 1)}% of the new sums</text>\n");
            for (int colour = 0; colour < groups.Length; colour++)
            {
                // Neighbours of the same colour in a row are one rectangle, which keeps the file small.
                StringBuilder shape = new();
                for (int b = 0; b < n; b++)
                    for (int a = 0; a < n; a++)
                    {
                        if (group(a, b) != colour) continue;
                        int from = a;
                        while (a + 1 < n && group(a + 1, b) == colour) a++;
                        shape.Append($"M{from} {n - 1 - b}h{a - from + 1}v1H{from}z");
                    }
                svg.Append($"<path transform=\"translate({x0} {top}) scale({cell})\" fill=\"{groups[colour].Colour}\" shape-rendering=\"crispEdges\" d=\"{shape}\"/>\n");
            }
            svg.Append($"<text x=\"{x0 + n * cell / 2}\" y=\"{top + n * cell + 20}\" font-size=\"13\" fill=\"{TextColor}\" text-anchor=\"middle\">first number, 0 to 52</text>\n");
        }
        double middle = top + n * cell / 2.0;
        svg.Append($"<text x=\"18\" y=\"{F(middle, 1)}\" font-size=\"13\" fill=\"{TextColor}\" text-anchor=\"middle\" transform=\"rotate(-90 18 {F(middle, 1)})\">second number, 0 to 52</text>\n");
        svg.Append("</svg>\n");
        return svg.ToString();
    }

    /// <summary>Where the network keeps each number, after memorizing and at the end.</summary>
    private static string Numbers(string path)
    {
        double[][] rows = [.. File.ReadLines(path).Skip(1).Select(line => line.Split(',').Select(Num).ToArray())];
        // Numbers next to each other on the circle differ by the inverse of the number of turns.
        int turns = (int)rows[0][1], hop = Enumerable.Range(1, rows.Length - 1).First(h => h * turns % rows.Length == 1);
        const double radius = 200.0, centreY = 288.0;

        StringBuilder svg = Canvas("Where the network keeps each number", 520, 30);
        for (int panel = 0; panel < 2; panel++)
        {
            double centreX = panel == 0 ? 222.0 : 678.0;
            (double X, double Y) At(int number) => (rows[number][2 + panel * 2], rows[number][3 + panel * 2]);
            double reach = Enumerable.Range(0, rows.Length).Max(i => Math.Sqrt(Math.Pow(At(i).X, 2) + Math.Pow(At(i).Y, 2)));
            // Turn the drawing so that 0 is at the top and the numbers grow clockwise.
            double zero = Math.Atan2(At(0).Y, At(0).X);
            double way = Enumerable.Range(0, rows.Length).Sum(i =>
            {
                (double X, double Y) p = At(i), q = At((i + hop) % rows.Length);
                return p.X * q.Y - p.Y * q.X;
            }) > 0 ? 1.0 : -1.0;
            (double X, double Y) Place(int number)
            {
                (double x, double y) = At(number);
                double angle = (Math.Atan2(y, x) - zero) * way, far = Math.Sqrt(x * x + y * y) / reach * radius;
                return (centreX + far * Math.Sin(angle), centreY - far * Math.Cos(angle));
            }
            svg.Append($"<text x=\"{F(centreX, 0)}\" y=\"58\" font-size=\"14\" font-weight=\"600\" fill=\"#0f172a\" text-anchor=\"middle\">{(panel == 0 ? "step 1,000: memorized" : "step 12,000: the rule")}</text>\n");
            for (int i = 0; i < rows.Length; i++)
            {
                (double x, double y) = Place(i);
                bool marked = i % hop == 0 && i / hop < 5; // 0 and the next four numbers of the circle
                svg.Append($"<text x=\"{F(x, 1)}\" y=\"{F(y + 4.5, 1)}\" font-size=\"{(marked ? 14 : 12)}\" font-weight=\"{(marked ? 700 : 400)}\" fill=\"{(marked ? "#dc2626" : TextColor)}\" text-anchor=\"middle\">{i}</text>\n");
            }
        }
        svg.Append("</svg>\n");
        return svg.ToString();
    }

    private static string Chart(
        string title,
        string xLabel,
        string yLabel,
        double xMax,
        double yMin,
        double yMax,
        double[] yTicks,
        Func<double, string> yFormat,
        List<Series> series,
        RightAxis? right,
        double? shadeUntil)
    {
        const double width = 900.0, height = 460.0;
        double marginRight = right is null ? 150.0 : 232.0;
        const double marginLeft = 78.0, marginTop = 46.0, marginBottom = 52.0;
        double plotWidth = width - marginLeft - marginRight;
        double plotHeight = height - marginTop - marginBottom;
        double xStep = Math.Ceiling(xMax / 6.0 / 500.0) * 500.0; // at most six ticks, on round steps

        double Sx(double x) => marginLeft + plotWidth * Math.Clamp(x / xMax, 0.0, 1.0);
        double Sy(double y) => marginTop + plotHeight * (1.0 - Math.Clamp((y - yMin) / (yMax - yMin), 0.0, 1.0));
        double SyRight(double y, RightAxis axis) =>
            marginTop + plotHeight * (1.0 - Math.Clamp((y - axis.Min) / (axis.Max - axis.Min), 0.0, 1.0));

        StringBuilder svg = Canvas(title);

        if (shadeUntil is { } until)
        {
            svg.Append($"<rect x=\"{F(Sx(0), 1)}\" y=\"{F(marginTop, 1)}\" width=\"{F(Sx(until) - Sx(0), 1)}\" height=\"{F(plotHeight, 1)}\" fill=\"#f1f5f9\" opacity=\"0.85\"/>\n");
            // The label goes in the gap between the two highest gridlines, where neither
            // curve passes. Placed near the top of the band it was struck out by the line
            // for 100%, and in the middle of the band it landed next to the line for 50%.
            double labelX = Sx(until / 2.0);
            double labelY = (Sy(yTicks[^1]) + Sy(yTicks[^2])) / 2.0;
            svg.Append($"<text x=\"{F(labelX, 1)}\" y=\"{F(labelY + 4.0, 1)}\" font-size=\"12\" fill=\"{TextColor}\" text-anchor=\"middle\">memorization</text>\n");
        }

        foreach (double tick in yTicks)
        {
            double y = Sy(tick);
            svg.Append($"<line x1=\"{F(marginLeft, 1)}\" y1=\"{F(y, 1)}\" x2=\"{F(marginLeft + plotWidth, 1)}\" y2=\"{F(y, 1)}\" stroke=\"{GridColor}\" stroke-width=\"1\"/>\n");
            svg.Append($"<text x=\"{F(marginLeft - 10.0, 1)}\" y=\"{F(y + 4.5, 1)}\" font-size=\"13\" fill=\"{TextColor}\" text-anchor=\"end\">{yFormat(tick)}</text>\n");
        }
        for (double value = 0.0; value <= xMax + 1e-9; value += xStep)
        {
            double x = Sx(value);
            svg.Append($"<line x1=\"{F(x, 1)}\" y1=\"{F(marginTop, 1)}\" x2=\"{F(x, 1)}\" y2=\"{F(marginTop + plotHeight, 1)}\" stroke=\"{GridColor}\" stroke-width=\"1\"/>\n");
            svg.Append($"<text x=\"{F(x, 1)}\" y=\"{F(marginTop + plotHeight + 20.0, 1)}\" font-size=\"13\" fill=\"{TextColor}\" text-anchor=\"middle\">{F(value, 0)}</text>\n");
        }
        svg.Append($"<line x1=\"{F(marginLeft, 1)}\" y1=\"{F(marginTop + plotHeight, 1)}\" x2=\"{F(marginLeft + plotWidth, 1)}\" y2=\"{F(marginTop + plotHeight, 1)}\" stroke=\"{AxisColor}\" stroke-width=\"1.5\"/>\n");
        svg.Append($"<line x1=\"{F(marginLeft, 1)}\" y1=\"{F(marginTop, 1)}\" x2=\"{F(marginLeft, 1)}\" y2=\"{F(marginTop + plotHeight, 1)}\" stroke=\"{AxisColor}\" stroke-width=\"1.5\"/>\n");
        svg.Append($"<text x=\"{F(marginLeft + plotWidth / 2.0, 1)}\" y=\"{F(height - 12.0, 1)}\" font-size=\"13\" fill=\"{TextColor}\" text-anchor=\"middle\">{xLabel}</text>\n");
        svg.Append($"<text x=\"18\" y=\"{F(marginTop + plotHeight / 2.0, 1)}\" font-size=\"13\" fill=\"{TextColor}\" transform=\"rotate(-90 18 {F(marginTop + plotHeight / 2.0, 1)})\" text-anchor=\"middle\">{yLabel}</text>\n");

        if (right is not null)
        {
            double xr = marginLeft + plotWidth;
            svg.Append($"<line x1=\"{F(xr, 1)}\" y1=\"{F(marginTop, 1)}\" x2=\"{F(xr, 1)}\" y2=\"{F(marginTop + plotHeight, 1)}\" stroke=\"{right.Color}\" stroke-width=\"1.5\"/>\n");
            foreach (double tick in right.Ticks)
            {
                double y = SyRight(tick, right);
                svg.Append($"<line x1=\"{F(xr, 1)}\" y1=\"{F(y, 1)}\" x2=\"{F(xr + 5.0, 1)}\" y2=\"{F(y, 1)}\" stroke=\"{right.Color}\" stroke-width=\"1.5\"/>\n");
                svg.Append($"<text x=\"{F(xr + 10.0, 1)}\" y=\"{F(y + 4.5, 1)}\" font-size=\"13\" fill=\"{right.Color}\">{F(tick * 100.0, 0)}%</text>\n");
            }
            double labelX = xr + 54.0;
            svg.Append($"<text x=\"{F(labelX, 1)}\" y=\"{F(marginTop + plotHeight / 2.0, 1)}\" font-size=\"13\" fill=\"{right.Color}\" text-anchor=\"middle\" transform=\"rotate(-90 {F(labelX, 1)} {F(marginTop + plotHeight / 2.0, 1)})\">{right.Label}</text>\n");
        }

        for (int i = 0; i < series.Count; i++)
        {
            Series s = series[i];
            IEnumerable<string> points = s.Points.Select(p =>
            {
                double y = right is not null && s.Axis == 1 ? SyRight(p.Y, right) : Sy(p.Y);
                return $"{F(Sx(p.X), 1)},{F(y, 1)}";
            });
            svg.Append($"<polyline fill=\"none\" stroke=\"{s.Color}\" stroke-width=\"{F(s.Width, 1)}\" stroke-linejoin=\"round\" points=\"{string.Join(' ', points)}\"/>\n");
            double ly = marginTop + 14.0 + i * 20.0;
            double lx = marginLeft + plotWidth + (right is null ? 16.0 : 70.0);
            svg.Append($"<line x1=\"{F(lx, 1)}\" y1=\"{F(ly, 1)}\" x2=\"{F(lx + 24.0, 1)}\" y2=\"{F(ly, 1)}\" stroke=\"{s.Color}\" stroke-width=\"{F(s.Width, 1)}\"/>\n");
            svg.Append($"<text x=\"{F(lx + 30.0, 1)}\" y=\"{F(ly + 4.5, 1)}\" font-size=\"13\" fill=\"{TextColor}\">{s.Label}</text>\n");
        }

        svg.Append("</svg>\n");
        return svg.ToString();
    }
}
