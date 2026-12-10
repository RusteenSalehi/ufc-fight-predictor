import { render, screen, within } from "@testing-library/react";
import { describe, expect, test } from "vitest";
import { performanceEmpty, performanceLive } from "../test/fixtures";
import { groupReasons } from "../labels";
import { DataLabels } from "./DataLabels";
import { LiveRecord } from "./LiveRecord";
import { ModelVsMarket } from "./ModelVsMarket";
import { ProbabilityBar } from "./ProbabilityBar";

describe("ProbabilityBar", () => {
  test("draws each side at its probability and labels both", () => {
    render(
      <ProbabilityBar
        pA={0.3}
        pB={0.7}
        nameA="Avery Stone"
        nameB="Bruno Vale"
      />,
    );
    expect(screen.getByTestId("bar-a")).toHaveStyle({ width: "30%" });
    expect(screen.getByTestId("bar-b")).toHaveStyle({ width: "70%" });
    expect(screen.getByTestId("label-a")).toHaveTextContent("30%");
    expect(screen.getByTestId("label-b")).toHaveTextContent("70%");
    expect(screen.getByRole("img")).toHaveAccessibleName(
      "Win probability: Avery Stone 30%, Bruno Vale 70%",
    );
  });

  test("labels add up to 100 where rounding each side would not", () => {
    render(<ProbabilityBar pA={0.495} pB={0.505} nameA="A" nameB="B" />);
    expect(screen.getByTestId("label-a")).toHaveTextContent("49%");
    expect(screen.getByTestId("label-b")).toHaveTextContent("51%");
  });
});

describe("DataLabels", () => {
  const reasons = [
    "debut: Tomas Newman has no earlier UFC bout in the dataset",
    "attribute gap: no height, reach for Tomas Newman",
    "stale stats: June Holt fought at an event the dataset lacks",
  ];

  test("stale-stats reasons get their own label", () => {
    expect(groupReasons(reasons)).toEqual({
      limited: reasons.slice(0, 2),
      stale: reasons.slice(2),
    });
  });

  test("renders each label with its reasons as text", () => {
    render(<DataLabels reasons={reasons} />);
    expect(screen.getByText("Limited data")).toBeInTheDocument();
    expect(screen.getByText("Stale stats")).toBeInTheDocument();
    expect(
      screen.getByText(
        "Debut: Tomas Newman has no earlier UFC bout in the dataset",
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Attribute gap: no height, reach for Tomas Newman"),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "Stale stats: June Holt fought at an event the dataset lacks",
      ),
    ).toBeInTheDocument();
  });

  test("only the labels that apply", () => {
    render(<DataLabels reasons={["stale stats: someone fought recently"]} />);
    expect(screen.queryByText("Limited data")).not.toBeInTheDocument();
    expect(screen.getByText("Stale stats")).toBeInTheDocument();
  });

  test("nothing for a bout with full data", () => {
    const { container } = render(<DataLabels reasons={[]} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("LiveRecord", () => {
  test("an honest empty state before any result exists", () => {
    render(<LiveRecord live={performanceEmpty.live} />);
    expect(screen.getByText("No live results yet")).toBeInTheDocument();
    expect(screen.getByTestId("live-empty")).toHaveTextContent(
      "Nothing has been scored yet",
    );
    // no metric is shown when nothing is scored
    expect(screen.queryByText("Log loss")).not.toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  test("scored bouts show metrics and the bout list", () => {
    render(<LiveRecord live={performanceLive.live} />);
    expect(screen.queryByText("No live results yet")).not.toBeInTheDocument();
    expect(screen.getAllByText("Log loss").length).toBeGreaterThan(0);
    const table = screen.getByRole("table", {
      name: "Live predictions and their results",
    });
    expect(within(table).getByText("Lena Moss won")).toBeInTheDocument();
    expect(within(table).getByText("Waiting for results")).toBeInTheDocument();
  });

  test("each settled bout names its result source; a disputed bout is flagged", () => {
    render(<LiveRecord live={performanceLive.live} />);
    const table = screen.getByRole("table", {
      name: "Live predictions and their results",
    });
    const row = (name: string) =>
      within(table)
        .getAllByRole("row")
        .find((r) => r.textContent?.includes(name))!;
    expect(within(row("Lena Moss")).getByText("Dataset")).toBeInTheDocument();
    expect(within(row("Kim Ash")).getByText("Wikipedia")).toBeInTheDocument();
    expect(
      within(row("Eve Hart")).getByText(
        "Sources disagree; not scored until checked",
      ),
    ).toBeInTheDocument();
    expect(screen.getByTestId("result-sources")).toHaveTextContent(
      "2 from the dataset, 1 from Wikipedia",
    );
  });
});

describe("ModelVsMarket", () => {
  test("shows the disclaimer, the sample size, every strategy and the exclusions", () => {
    const data = performanceLive.model_vs_market!;
    render(<ModelVsMarket data={data} />);
    expect(
      screen.getByText("A simulation, not betting advice"),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/not betting advice\. No money was staked/),
    ).toBeInTheDocument();
    const sample = screen.getByTestId("market-sample");
    expect(
      within(sample).getByText("Bouts in the sample").nextSibling,
    ).toHaveTextContent(String(data.sample.bouts));
    const table = screen.getByRole("table", {
      name: "Simulated results by strategy",
    });
    for (const s of data.strategies)
      expect(within(table).getByText(s.name)).toBeInTheDocument();
    expect(within(table).getAllByText("+$130")).toHaveLength(2); // model pick and model edge
    expect(screen.getByTestId("market-exclusions")).toHaveTextContent(
      "1 excluded: last snapshot more than 24 hours before the start",
    );
    expect(
      screen.getByText("Closing market (Pinnacle, vig removed)"),
    ).toBeInTheDocument();
    const clv = within(screen.getByTestId("market-clv"));
    expect(clv.getByText(data.clv.explanation)).toBeInTheDocument();
    const clvTable = clv.getByRole("table", {
      name: "Closing line value by strategy",
    });
    for (const s of data.clv.strategies)
      expect(within(clvTable).getByText(s.name)).toBeInTheDocument();
    expect(
      clv.getByText(
        /2 of 3 settled live bouts have both prices\. 1 excluded: no closing price\./,
      ),
    ).toBeInTheDocument();
  });

  test("says why when there is no market comparison", () => {
    render(<ModelVsMarket data={performanceEmpty.model_vs_market!} />);
    expect(
      screen.getByText("Market comparison not available"),
    ).toBeInTheDocument();
    expect(
      screen.getByText("A simulation, not betting advice"),
    ).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });
});
