
"""SentinelAI MCP server (FastMCP, stdio): lets an AI assistant (Claude Desktop, MCP Inspector)
check the fraud model, inspect drift and run the self-healing agent through tools.

The tools are thin wrappers over the HTTP API, so the same server works against the laptop
(http://localhost:8000) or the live Railway deploy (SENTINEL_API_URL).

Run:  python -m sentinel.mcp_server            (stdio; started by the MCP client)
"""

import json
import os
import urllib.request

from fastmcp import FastMCP


# ---------------------------------------------------------
# API CONFIGURATION
# ---------------------------------------------------------

# Read the FastAPI backend URL from an environment variable.
#
# SENTINEL_API_URL allows us to choose which SentinelAI backend to contact.
#
# If the variable is not set, use the deployed Railway API.
#
# Example local development:
# SENTINEL_API_URL=http://localhost:8000
#
# Example cloud deployment:
# SENTINEL_API_URL=https://your-railway-app.up.railway.app
#
# rstrip("/") removes a trailing slash so URLs can be safely
# combined with endpoint paths later.
API_URL = os.environ.get("SENTINEL_API_URL",
                         "https://sentinelai-production-76e30aec.up.railway.app").rstrip("/")


# List of drift scenarios that the MCP tools are allowed to request.
#
# none                 = use the original data without injecting drift.
# covariate_shift      = transaction feature distributions change.
# scale_change         = feature spread increases or decreases.
# feature_corruption   = one or more features contain corrupted values.
# prior_shift          = fraud percentage changes.
# concept_drift        = relationship between features and fraud labels changes.
#
# This allowlist prevents callers from sending unsupported scenario names.
SCENARIOS = ("none", "covariate_shift", "scale_change", "feature_corruption", "prior_shift",
             "concept_drift")


# Create the MCP server and give it the name "sentinelai".
#
# FastMCP handles the MCP protocol:
# - Makes Python functions available as MCP tools.
# - Receives tool calls from MCP clients.
# - Sends the function results back to those clients.
#
# Examples of MCP clients:
# Claude Desktop and MCP Inspector.
mcp = FastMCP("sentinelai")


# ---------------------------------------------------------
# COMMON HTTP HELPER
# ---------------------------------------------------------

def _call(path: str, body: dict | None = None, timeout: float = 60) -> dict | list:
    """
    Send an HTTP request to the SentinelAI FastAPI backend.

    path:
        API endpoint to call, such as /health or /agent/run.

    body:
        Optional JSON request body.
        If provided, send POST. If absent, send GET.

    timeout:
        Maximum time to wait for the backend response, in seconds.

    Returns:
        The backend's JSON response converted into a Python dictionary
        or list.

    All MCP tools use this helper instead of implementing their
    own HTTP communication.
    """

    # Construct the HTTP request.
    req = urllib.request.Request(

        # Combine the configured backend URL with the requested endpoint.
        f"{API_URL}{path}",

        # Choose the HTTP method:
        # body is provided -> POST (sending data to the backend).
        # body is None     -> GET (requesting existing information).
        method="POST" if body is not None else "GET",

        # Convert the Python dictionary into JSON bytes for the request.
        # If there is no body, send None.
        data=json.dumps(body).encode() if body is not None else None,

        # Tell the backend that the request body is JSON.
        # User-Agent identifies requests coming from this MCP server.
        headers={"Content-Type": "application/json", "User-Agent": "sentinelai-mcp/0.2"})

    # Open the HTTP connection and wait for the response.
    # The 'with' statement ensures the response is properly closed.
    with urllib.request.urlopen(req, timeout=timeout) as resp:

        # Read the response bytes and convert the JSON into Python data.
        # The MCP tool will return this result to the AI assistant.
        return json.loads(resp.read())


# ---------------------------------------------------------
# MCP TOOL 1: MODEL HEALTH
# ---------------------------------------------------------

@mcp.tool
def model_health() -> dict:
    """
    Check which fraud detection model is serving and whether
    the SentinelAI backend reports that it is healthy.

    The MCP client can call this tool when it wants to check
    the current model's health.
    """

    # Call the FastAPI health endpoint.
    # This MCP tool does not calculate model health itself.
    # It forwards the request to FastAPI and returns its response.
    return _call("/health")


# ---------------------------------------------------------
# MCP TOOL 2: DRIFT REPORT
# ---------------------------------------------------------

@mcp.tool
def drift_report(last_n: int = 1000) -> dict:
    """
    Get drift information from recent real model predictions.

    last_n:
        Number of recent prediction records to inspect.
        Defaults to 1,000.

    The backend compares recent prediction data against
    the historical reference distribution.

    It returns detector results such as PSI, KS,
    Isolation Forest, ADWIN, and the overall severity.

    At least 50 logged predictions are required by the API.
    """

    # Convert last_n to an integer and add it as a URL query parameter.
    #
    # Example:
    # last_n = 1000
    # endpoint = /drift/report?last_n=1000
    #
    # This is a GET request because no request body is supplied.
    return _call(f"/drift/report?last_n={int(last_n)}")


# ---------------------------------------------------------
# MCP TOOL 3: SIMULATE DRIFT
# ---------------------------------------------------------

@mcp.tool
def simulate_drift(scenario: str = "covariate_shift") -> dict:
    """
    Simulate a drift scenario using a labelled transaction window.

    scenario:
        Which artificial drift scenario to inject.
        Defaults to covariate_shift.

    Returns:
        The verdict from each drift detector.

    This is useful for demonstrating and testing whether
    the different detectors identify the expected changes.
    """

    # Validate the requested scenario against the allowlist.
    #
    # If the AI assistant sends an unsupported scenario name,
    # stop execution and raise an error instead of sending
    # an invalid request to the backend.
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")

    # Send a POST request to the drift simulation endpoint.
    #
    # scenario = type of artificial drift to inject.
    # n_rows   = number of transactions in the demo window.
    #
    # The FastAPI backend performs the actual simulation
    # and runs the drift detectors.
    return _call("/drift/simulate", {"scenario": scenario, "n_rows": 10_000})


# ---------------------------------------------------------
# MCP TOOL 4: RUN SELF-HEALING AGENT
# ---------------------------------------------------------

@mcp.tool
def run_agent(scenario: str = "concept_drift") -> dict:
    """
    Run the complete Sentinel self-healing workflow.

    scenario:
        Drift scenario used to create the incoming transaction window.
        Defaults to concept_drift.

    The backend executes:
        diagnose -> assess -> decide -> execute (if retraining)
        -> report.

    Returns:
        The final incident information, including the selected action,
        reason, model evaluation results, and model versions.

    Important:
        This tool can trigger retraining and potentially promote
        a new model version. It is not just a read-only inspection tool.
    """

    # Validate the scenario before sending the request.
    # Only scenarios defined in SCENARIOS are accepted.
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")

    # Send a POST request to the agent endpoint.
    #
    # The backend:
    # 1. Creates the requested drifted transaction window.
    # 2. Runs the Sentinel agent.
    # 3. Lets the policy decide whether retraining is needed.
    # 4. Executes retraining and promotion checks if requested.
    # 5. Creates and saves an incident report.
    #
    # The MCP server only requests this operation.
    # The actual agent workflow runs inside the FastAPI backend.
    return _call("/agent/run", {"scenario": scenario, "n_rows": 10_000})


# ---------------------------------------------------------
# MCP TOOL 5: LIST INCIDENTS
# ---------------------------------------------------------

@mcp.tool
def list_incidents(last_n: int = 10) -> list:
    """
    Retrieve the most recent SentinelAI incident reports.

    last_n:
        Maximum number of incident records to return.
        Defaults to 10.

    Returns:
        A list of incident dictionaries, with the newest incident last.
    """

    # Request the latest incident records from the FastAPI backend.
    #
    # Example:
    # last_n = 10
    # endpoint = /incidents?last_n=10
    #
    # The backend reads the incident log and returns the records.
    return _call(f"/incidents?last_n={int(last_n)}")


# ---------------------------------------------------------
# START MCP SERVER
# ---------------------------------------------------------

# This condition runs only when this module is started directly.
# Importing it from another Python module will not start the server.
if __name__ == "__main__":

    # Start the MCP server using stdio transport.
    #
    # stdio = standard input + standard output.
    #
    # The MCP client (for example, Claude Desktop) starts this Python
    # process and communicates with it through these input/output streams.
    #
    # The server waits for tool requests, executes the corresponding
    # Python functions, and sends their results back to the client.
    #
    # No separate HTTP server is started here.
    # HTTP communication happens between this MCP server and FastAPI.
    mcp.run()   # stdio transport by default
