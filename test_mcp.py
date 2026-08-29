import asyncio

from filesystem_mcp_server import mcp


async def main():

    print("\nMCP RESOURCE TEST")
    print("=================")

    # --------------------------------------------------------
    # RESOURCE DISCOVERY
    # --------------------------------------------------------

    print("\nAVAILABLE RESOURCES")
    print("-------------------")

    resources = await mcp.list_resources()

    print(resources)

    # --------------------------------------------------------
    # RESOURCE TEMPLATE DISCOVERY
    # --------------------------------------------------------

    print("\nAVAILABLE RESOURCE TEMPLATES")
    print("----------------------------")

    templates = await mcp.list_resource_templates()

    print(templates)

    # --------------------------------------------------------
    # READ RESUME LIST RESOURCE
    # --------------------------------------------------------

    print("\nREADING resumes://list")
    print("---------------------")

    result = await mcp.read_resource(
        "resumes://list"
    )

    print(result)

    # --------------------------------------------------------
    # READ INDIVIDUAL RESUME RESOURCE
    # --------------------------------------------------------

    print("\nREADING INDIVIDUAL RESUME")
    print("-------------------------")

    result = await mcp.read_resource(
        "resume://01_Arjun_Mehta_Python_Django.pdf"
    )

    print(result)


if __name__ == "__main__":

    asyncio.run(main())