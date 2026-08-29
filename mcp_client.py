"""
mcp_client.py

MCP client for the RAG Resume Matching Agent.

This client connects to:
    filesystem_mcp_server.py

It supports:
    - MCP tools
    - MCP resources
    - MCP resource templates
    - Reading resumes through MCP
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional


# ============================================================
# MCP IMPORTS
# ============================================================

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    MCP_AVAILABLE = True

except ImportError as exc:
    MCP_AVAILABLE = False
    MCP_IMPORT_ERROR = exc


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# IMPORTANT:
# Your actual server file is filesystem_mcp_server.py
MCP_SERVER_FILE = BASE_DIR / "filesystem_mcp_server.py"

PYTHON_EXECUTABLE = sys.executable


# ============================================================
# MCP CLIENT CLASS
# ============================================================

class MCPClient:
    """
    Small wrapper around the official MCP Python client.

    The client starts filesystem_mcp_server.py as a subprocess
    and communicates with it over stdio.
    """

    def __init__(self, server_file: Optional[str] = None):
        self.server_file = Path(
            server_file if server_file else MCP_SERVER_FILE
        ).resolve()

        self.session: Optional[ClientSession] = None

        self._stdio_context = None
        self._session_context = None

        self.connected = False

    # --------------------------------------------------------
    # CONNECT
    # --------------------------------------------------------

    async def connect(self) -> bool:
        """
        Start the MCP server and initialize the MCP session.
        """

        if not MCP_AVAILABLE:
            print("MCP SDK is not installed.")
            print(f"Import error: {MCP_IMPORT_ERROR}")
            return False

        if not self.server_file.exists():
            print()
            print("MCP SERVER FILE NOT FOUND")
            print("------------------------")
            print(f"Expected:")
            print(f"  {self.server_file}")
            print()
            print("Files currently available in the project:")
            for file in sorted(BASE_DIR.glob("*mcp*.py")):
                print(f"  - {file.name}")
            print()
            return False

        try:
            server_params = StdioServerParameters(
                command=PYTHON_EXECUTABLE,
                args=[str(self.server_file)],
                env=os.environ.copy(),
            )

            self._stdio_context = stdio_client(server_params)

            read_stream, write_stream = await self._stdio_context.__aenter__()

            self._session_context = ClientSession(
                read_stream,
                write_stream,
            )

            self.session = await self._session_context.__aenter__()

            await self.session.initialize()

            self.connected = True

            return True

        except Exception as exc:
            self.connected = False

            print()
            print("MCP CONNECTION ERROR:")
            print(str(exc))
            print()

            await self._cleanup()

            return False

    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    async def _cleanup(self):
        """
        Safely close the MCP session and stdio connection.
        """

        try:
            if self._session_context is not None:
                await self._session_context.__aexit__(
                    None,
                    None,
                    None,
                )
        except Exception:
            pass

        self._session_context = None
        self.session = None

        try:
            if self._stdio_context is not None:
                await self._stdio_context.__aexit__(
                    None,
                    None,
                    None,
                )
        except Exception:
            pass

        self._stdio_context = None
        self.connected = False

    async def close(self):
        """
        Public cleanup method.
        """

        await self._cleanup()

    # --------------------------------------------------------
    # TOOLS
    # --------------------------------------------------------

    async def list_tools(self):
        """
        Return available MCP tools.
        """

        if not self.connected or self.session is None:
            return []

        result = await self.session.list_tools()

        return result.tools

    async def call_tool(
        self,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
    ):
        """
        Call an MCP tool.
        """

        if not self.connected or self.session is None:
            raise RuntimeError("MCP client is not connected.")

        if arguments is None:
            arguments = {}

        return await self.session.call_tool(
            tool_name,
            arguments,
        )

    # --------------------------------------------------------
    # RESOURCES
    # --------------------------------------------------------

    async def list_resources(self):
        """
        Return concrete MCP resources.
        """

        if not self.connected or self.session is None:
            return []

        result = await self.session.list_resources()

        return result.resources

    async def list_resource_templates(self):
        """
        Return MCP resource templates.

        IMPORTANT:
        With the current Python SDK the Python attribute is:

            result.resource_templates

        NOT:

            result.resourceTemplates
        """

        if not self.connected or self.session is None:
            return []

        result = await self.session.list_resource_templates()

        # Current MCP Python SDK
        if hasattr(result, "resource_templates"):
            return result.resource_templates

        # Compatibility fallback for older SDK representations
        if hasattr(result, "resourceTemplates"):
            return result.resourceTemplates

        return []

    async def read_resource(self, uri: str) -> str:
        """
        Read an MCP resource and return its text content.

        Example:

            await client.read_resource("resumes://list")

        or:

            await client.read_resource(
                "resume://01_Arjun_Mehta_Python_Django.pdf"
            )
        """

        if not self.connected or self.session is None:
            raise RuntimeError("MCP client is not connected.")

        result = await self.session.read_resource(uri)

        contents = getattr(result, "contents", [])

        if not contents:
            return ""

        output = []

        for item in contents:

            # Current Python SDK uses .text for text resources.
            if hasattr(item, "text") and item.text is not None:
                output.append(str(item.text))
                continue

            # Blob fallback.
            if hasattr(item, "blob") and item.blob is not None:
                output.append(str(item.blob))
                continue

            # Generic fallback.
            if hasattr(item, "content") and item.content is not None:
                output.append(str(item.content))
                continue

            output.append(str(item))

        return "\n".join(output)

    # --------------------------------------------------------
    # RESUME HELPERS
    # --------------------------------------------------------

    async def get_resume_list(self) -> list[dict[str, Any]]:
        """
        Read resumes://list and return the parsed resume list.
        """

        content = await self.read_resource("resumes://list")

        if not content:
            return []

        try:
            data = json.loads(content)

        except json.JSONDecodeError:
            print("Warning: resumes://list did not return valid JSON.")
            return []

        resumes = data.get("resumes", [])

        if not isinstance(resumes, list):
            return []

        return resumes

    async def get_resume(self, filename: str) -> str:
        """
        Read an individual resume using the MCP resource template.

        Example:

            get_resume(
                "01_Arjun_Mehta_Python_Django.pdf"
            )
        """

        if not filename:
            raise ValueError("Resume filename cannot be empty.")

        # The server exposes:
        #
        # resume://{filename}
        #
        # Therefore we construct the URI here.
        uri = f"resume://{filename}"

        return await self.read_resource(uri)

    async def search_resume(
        self,
        filename: str,
        query: str,
    ):
        """
        Use the MCP search_in_file tool if available.
        """

        return await self.call_tool(
            "search_in_file",
            {
                "filename": filename,
                "query": query,
            },
        )

    # --------------------------------------------------------
    # WRITE FILE
    # --------------------------------------------------------

    async def write_file(
        self,
        filename: str,
        content: str,
    ):
        """
        Call the MCP write_file tool.
        """

        return await self.call_tool(
            "write_file",
            {
                "filename": filename,
                "content": content,
            },
        )

    # --------------------------------------------------------
    # DIRECTORY WATCH
    # --------------------------------------------------------

    async def watch_directory(
        self,
        directory: str = "resumes",
    ):
        """
        Call the MCP watch_directory tool if supported.
        """

        return await self.call_tool(
            "watch_directory",
            {
                "directory": directory,
            },
        )


# ============================================================
# SIMPLE HELPER FUNCTIONS
# ============================================================

async def create_mcp_client() -> Optional[MCPClient]:
    """
    Create and connect an MCP client.

    Returns:
        MCPClient if successful
        None if connection fails
    """

    client = MCPClient()

    success = await client.connect()

    if not success:
        return None

    return client


async def get_resume_from_mcp(filename: str) -> Optional[str]:
    """
    Convenience function for the RAG application.

    Connects to MCP, reads one resume, then disconnects.
    """

    client = MCPClient()

    try:
        if not await client.connect():
            return None

        return await client.get_resume(filename)

    except Exception as exc:
        print(f"MCP resume read error: {exc}")
        return None

    finally:
        await client.close()


async def get_all_resumes_from_mcp():
    """
    Convenience function that reads the resume list and then
    loads every resume through the MCP resource template.
    """

    client = MCPClient()

    try:
        if not await client.connect():
            return []

        resume_list = await client.get_resume_list()

        results = []

        for resume in resume_list:

            filename = resume.get("filename")

            if not filename:
                continue

            try:
                content = await client.get_resume(filename)

                results.append(
                    {
                        "filename": filename,
                        "content": content,
                        "size": resume.get("size"),
                    }
                )

            except Exception as exc:
                print(
                    f"Warning: Could not read "
                    f"{filename}: {exc}"
                )

        return results

    finally:
        await client.close()


# ============================================================
# INTEGRATION TEST
# ============================================================

async def run_integration_test():
    """
    Full MCP integration test.

    This is what runs when you execute:

        python mcp_client.py
    """

    print()
    print("=" * 40)
    print(" MCP CLIENT INTEGRATION TEST")
    print("=" * 40)
    print()

    # --------------------------------------------------------
    # Check MCP SDK
    # --------------------------------------------------------

    if not MCP_AVAILABLE:
        print("MCP CONNECTION ERROR:")
        print("The MCP Python SDK could not be imported.")
        print()
        print(f"Import error: {MCP_IMPORT_ERROR}")
        return

    # --------------------------------------------------------
    # Check server
    # --------------------------------------------------------

    print("MCP SERVER")
    print("----------")
    print(MCP_SERVER_FILE)
    print()

    if not MCP_SERVER_FILE.exists():

        print("MCP CONNECTION ERROR:")
        print(f"Server file not found:")
        print(MCP_SERVER_FILE)
        print()

        print("Available MCP Python files:")

        for file in sorted(BASE_DIR.glob("*mcp*.py")):
            print(f"  - {file.name}")

        print()
        return

    # --------------------------------------------------------
    # Connect
    # --------------------------------------------------------

    client = MCPClient()

    try:

        connected = await client.connect()

        if not connected:
            return

        print("CONNECTED SUCCESSFULLY")
        print()

        # ----------------------------------------------------
        # TOOLS
        # ----------------------------------------------------

        print("AVAILABLE MCP TOOLS")
        print("-------------------")

        tools = await client.list_tools()

        if not tools:
            print("(none)")

        else:
            for tool in tools:
                print(f"- {tool.name}")

        print()

        # ----------------------------------------------------
        # RESOURCES
        # ----------------------------------------------------

        print("AVAILABLE MCP RESOURCES")
        print("-----------------------")

        resources = await client.list_resources()

        if not resources:
            print("(none)")

        else:
            for resource in resources:
                print(
                    f"- {resource.name}: "
                    f"{resource.uri}"
                )

        print()

        # ----------------------------------------------------
        # RESOURCE TEMPLATES
        # ----------------------------------------------------

        print("AVAILABLE RESOURCE TEMPLATES")
        print("----------------------------")

        templates = await client.list_resource_templates()

        if not templates:
            print("(none)")

        else:
            for template in templates:

                name = getattr(
                    template,
                    "name",
                    "(unnamed)",
                )

                uri_template = getattr(
                    template,
                    "uri_template",
                    None,
                )

                if uri_template is None:
                    # Compatibility fallback
                    uri_template = getattr(
                        template,
                        "uriTemplate",
                        "(unknown)",
                    )

                print(
                    f"- {name}: "
                    f"{uri_template}"
                )

        print()

        # ----------------------------------------------------
        # READ RESOURCE: resumes://list
        # ----------------------------------------------------

        print("READING resumes://list")
        print("---------------------")

        resume_list_content = await client.read_resource(
            "resumes://list"
        )

        print(resume_list_content)

        print()

        # ----------------------------------------------------
        # READ FIRST RESUME
        # ----------------------------------------------------

        try:
            resume_data = json.loads(
                resume_list_content
            )

            resumes = resume_data.get(
                "resumes",
                [],
            )

        except json.JSONDecodeError:
            resumes = []

        if resumes:

            filename = resumes[0].get(
                "filename"
            )

            if filename:

                print("READING INDIVIDUAL RESUME")
                print("-------------------------")

                content = await client.get_resume(
                    filename
                )

                print(content)

                print()

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        print("=" * 40)
        print(" MCP TEST COMPLETED SUCCESSFULLY")
        print("=" * 40)
        print()

    except Exception as exc:

        print()
        print("MCP CONNECTION ERROR:")
        print(str(exc))
        print()

    finally:

        await client.close()


# ============================================================
# MAIN
# ============================================================

def main():
    """
    Synchronous entry point.
    """

    try:
        asyncio.run(
            run_integration_test()
        )

    except KeyboardInterrupt:
        print()
        print("MCP client stopped.")


if __name__ == "__main__":
    main()