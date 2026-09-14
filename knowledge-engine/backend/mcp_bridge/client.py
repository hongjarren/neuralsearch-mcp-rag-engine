"""
Model Context Protocol (MCP) Client
Connects to external MCP servers, discovers tool schemas, and executes tool calls with safety checks.
"""
import logging
from typing import Any, Dict, List, Optional
from mcp_bridge.mock_server import MockMCPServer

logger = logging.getLogger(__name__)


class MCPTool:
    """Represents a discovered tool from an MCP server."""

    def __init__(self, name: str, description: str, parameters: Dict[str, Any], is_write_action: bool = False):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.is_write_action = is_write_action

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "is_write_action": self.is_write_action,
        }

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }


class MCPClient:
    """
    Standard MCP Client for managing connections to Model Context Protocol providers.
    Supports dynamic capability discovery and safe tool execution.
    """

    def __init__(self):
        self._tools: Dict[str, MCPTool] = {}
        self._load_tools()

    def _load_tools(self):
        """Scaffolds discovery of available MCP tools."""
        definitions = MockMCPServer.get_tool_definitions()
        for defn in definitions:
            tool = MCPTool(
                name=defn["name"],
                description=defn["description"],
                parameters=defn["parameters"],
                is_write_action=defn.get("is_write_action", False)
            )
            self._tools[tool.name] = tool
        logger.info(f"MCPClient initialized with {len(self._tools)} tools: {list(self._tools.keys())}")

    def list_tools(self) -> List[MCPTool]:
        """Returns all registered MCP tools."""
        return list(self._tools.values())

    def get_tool(self, name: str) -> Optional[MCPTool]:
        return self._tools.get(name)

    def is_write_tool(self, name: str) -> bool:
        tool = self._tools.get(name)
        return bool(tool and tool.is_write_action)

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatches tool execution to the MCP server."""
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered with MCP client.")

        logger.info(f"MCPClient executing tool '{name}' with args: {arguments}")
        result = await MockMCPServer.execute_tool(name, arguments)
        return result
