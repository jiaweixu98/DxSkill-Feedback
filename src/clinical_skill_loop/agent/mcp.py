"""One-case stdio MCP server. Exposes only three observation tools."""

import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .tools import ClinicalTools, Observations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    tools = ClinicalTools(Observations(**json.loads(args.observations.read_text())))
    mcp = FastMCP("clinical-observations")

    @mcp.tool()
    def physical_examination() -> str:
        """Perform the physical examination and return the recorded findings."""
        return tools.physical_examination()

    @mcp.tool()
    def laboratory_tests(tests: list[str]) -> dict:
        """Request named laboratory tests or panels (e.g. CBC, BMP, CMP, LFTs,
        Urinalysis, Lipase, WBC, CRP). Return recorded values and reference ranges.
        Unavailable tests are not normal results. Use suggested catalog names to
        correct an unrecognized request; do not assume a missing test was done.
        """
        return tools.laboratory_tests(tests)

    @mcp.tool()
    def imaging(region: str, modality: str) -> dict:
        """Request an imaging report for a region (e.g. Abdomen, Chest) and
        modality (CT, Ultrasound, Radiograph, MRI, MRCP, HIDA). Each repeat request
        returns the next matching report in dataset order, if available.
        """
        return tools.imaging(region, modality)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
