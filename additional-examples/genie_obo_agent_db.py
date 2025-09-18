# Databricks notebook source
# MAGIC %md
# MAGIC # Mosaic AI Agent Framework: Author and deploy a dual Genie multi-agent system using OBO Authentication
# MAGIC
# MAGIC This notebook demonstrates how to build a multi-agent system using Mosaic AI Agent Framework and [LangGraph](https://blog.langchain.dev/langgraph-multi-agent-workflows/), where two [Genie](https://www.databricks.com/product/ai-bi/genie) agents work together using On-Behalf-Of-User authentication.
# MAGIC In this notebook, you:
# MAGIC 1. Author a multi-agent system using LangGraph with OBO authentication.
# MAGIC 1. Wrap the LangGraph agent with MLflow `ChatAgent` to ensure compatibility with Databricks features.
# MAGIC 1. Manually test the multi-agent system's output.
# MAGIC 1. Log and deploy the multi-agent system with proper API scopes.
# MAGIC
# MAGIC This example is based on [LangGraph documentation - Multi-agent supervisor example](https://github.com/langchain-ai/langgraph/blob/main/docs/docs/tutorials/multi_agent/agent_supervisor.ipynb)
# MAGIC
# MAGIC ## Why use dual Genie agents with OBO?
# MAGIC
# MAGIC Multi-agent systems consist of multiple AI agents working together, each with specialized capabilities. By using two Genie agents, you can have specialized data access patterns - for example, one agent focused on financial data and another on operational data, each with their own Genie spaces and access controls.
# MAGIC
# MAGIC With OBO authentication, each Genie agent acts as the specific user making the request, ensuring proper data access controls.
# MAGIC
# MAGIC ## Prerequisites
# MAGIC
# MAGIC - Address all `TODO`s in this notebook.
# MAGIC - Create two Genie Spaces, see Databricks documentation ([AWS](https://docs.databricks.com/aws/genie/set-up) | [Azure](https://learn.microsoft.com/azure/databricks/genie/set-up)).
# MAGIC - Ensure OBO authentication is enabled by a workspace admin.

# COMMAND ----------

# MAGIC %pip install -U -qqq mlflow-skinny[databricks] langgraph==0.3.4 databricks-langchain databricks-agents uv
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md 
# MAGIC
# MAGIC ## Define the dual Genie multi-agent system with OBO Authentication
# MAGIC
# MAGIC Create a multi-agent system in LangGraph using a supervisor agent node directing two Genie agents:
# MAGIC - **GenieAgent1**: First Genie agent for specialized data domain
# MAGIC - **GenieAgent2**: Second Genie agent for another specialized data domain
# MAGIC
# MAGIC #### Wrap the LangGraph agent using the `ChatAgent` interface
# MAGIC
# MAGIC Databricks recommends using `ChatAgent` to ensure compatibility with Databricks AI features and to simplify authoring multi-turn conversational agents using an open source standard. 
# MAGIC
# MAGIC The `LangGraphChatAgent` class implements the `ChatAgent` interface to wrap the LangGraph agent.
# MAGIC
# MAGIC See MLflow's [ChatAgent documentation](https://mlflow.org/docs/latest/python_api/mlflow.pyfunc.html#mlflow.pyfunc.ChatAgent).
# MAGIC
# MAGIC #### Write agent code to file
# MAGIC
# MAGIC Define the agent code in a single cell below. This lets you write the agent code to a local Python file, using the `%%writefile` magic command, for subsequent logging and deployment.
# MAGIC

# COMMAND ----------

# MAGIC %%writefile agent.py
# MAGIC import functools
# MAGIC from typing import Any, Generator, Literal, Optional
# MAGIC
# MAGIC import mlflow
# MAGIC from databricks.sdk import WorkspaceClient
# MAGIC from databricks_ai_bridge import ModelServingUserCredentials
# MAGIC from databricks_langchain import ChatDatabricks
# MAGIC from databricks_langchain.genie import GenieAgent
# MAGIC from langchain_core.runnables import RunnableLambda
# MAGIC from langgraph.graph import END, StateGraph
# MAGIC from langgraph.graph.state import CompiledStateGraph
# MAGIC from mlflow.langchain.chat_agent_langgraph import ChatAgentState
# MAGIC from mlflow.pyfunc import ChatAgent
# MAGIC from mlflow.types.agent import (
# MAGIC     ChatAgentChunk,
# MAGIC     ChatAgentMessage,
# MAGIC     ChatAgentResponse,
# MAGIC     ChatContext,
# MAGIC )
# MAGIC from pydantic import BaseModel
# MAGIC
# MAGIC mlflow.langchain.autolog()
# MAGIC
# MAGIC ############################################
# MAGIC # Define your LLM endpoint and system prompt
# MAGIC ############################################
# MAGIC
# MAGIC # TODO: Replace with your model serving endpoint
# MAGIC # multi-agent Genie works best with claude 3.7 or gpt 4o models.
# MAGIC LLM_ENDPOINT_NAME = "databricks-claude-3-7-sonnet"
# MAGIC llm = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)
# MAGIC
# MAGIC
# MAGIC ###################################################
# MAGIC ## Define constants for both Genie Spaces
# MAGIC ###################################################
# MAGIC
# MAGIC # TODO add GENIE_SPACE_ID_1 and description for first Genie space
# MAGIC # You can find the ID in the URL of the genie room /genie/rooms/<GENIE_SPACE_ID>
# MAGIC GENIE_SPACE_ID_1 = ""
# MAGIC genie_agent_1_description = "This first Genie agent can answer ..."
# MAGIC
# MAGIC # TODO add GENIE_SPACE_ID_2 and description for second Genie space
# MAGIC GENIE_SPACE_ID_2 = ""
# MAGIC genie_agent_2_description = "This second Genie agent can answer ..."
# MAGIC
# MAGIC
# MAGIC def create_genie_agents():
# MAGIC     """
# MAGIC     Create two Genie agents with OBO authentication.
# MAGIC     This function is called inside predict() to ensure user context is available.
# MAGIC     """
# MAGIC     # Create user-authenticated client for OBO access
# MAGIC     user_authenticated_client = WorkspaceClient(
# MAGIC         credentials_strategy=ModelServingUserCredentials()
# MAGIC     )
# MAGIC     
# MAGIC     # Create first Genie agent with OBO authentication
# MAGIC     genie_agent_1 = GenieAgent(
# MAGIC         genie_space_id=GENIE_SPACE_ID_1,
# MAGIC         genie_agent_name="GenieAgent1",
# MAGIC         description=genie_agent_1_description,
# MAGIC         client=user_authenticated_client,
# MAGIC     )
# MAGIC     
# MAGIC     # Create second Genie agent with OBO authentication
# MAGIC     genie_agent_2 = GenieAgent(
# MAGIC         genie_space_id=GENIE_SPACE_ID_2,
# MAGIC         genie_agent_name="GenieAgent2",
# MAGIC         description=genie_agent_2_description,
# MAGIC         client=user_authenticated_client,
# MAGIC     )
# MAGIC     
# MAGIC     return genie_agent_1, genie_agent_2
# MAGIC
# MAGIC
# MAGIC def create_multi_agent_graph(genie_agent_1, genie_agent_2):
# MAGIC     """
# MAGIC     Create the multi-agent graph with supervisor logic.
# MAGIC     """
# MAGIC     # TODO update the max number of iterations between supervisor and worker nodes
# MAGIC     # before returning to the user
# MAGIC     MAX_ITERATIONS = 3
# MAGIC     
# MAGIC     worker_descriptions = {
# MAGIC         "GenieAgent1": genie_agent_1_description,
# MAGIC         "GenieAgent2": genie_agent_2_description,
# MAGIC     }
# MAGIC     
# MAGIC     formatted_descriptions = "\n".join(
# MAGIC         f"- {name}: {desc}" for name, desc in worker_descriptions.items()
# MAGIC     )
# MAGIC     
# MAGIC     system_prompt = f"Decide between routing between the following workers or ending the conversation if an answer is provided. \n{formatted_descriptions}"
# MAGIC     options = ["FINISH"] + list(worker_descriptions.keys())
# MAGIC     FINISH = {"next_node": "FINISH"}
# MAGIC     
# MAGIC     def supervisor_agent(state):
# MAGIC         count = state.get("iteration_count", 0) + 1
# MAGIC         if count > MAX_ITERATIONS:
# MAGIC             return FINISH
# MAGIC         
# MAGIC         class nextNode(BaseModel):
# MAGIC             next_node: Literal[tuple(options)]
# MAGIC     
# MAGIC         preprocessor = RunnableLambda(
# MAGIC             lambda state: [{"role": "system", "content": system_prompt}] + state["messages"]
# MAGIC         )
# MAGIC         supervisor_chain = preprocessor | llm.with_structured_output(nextNode)
# MAGIC         next_node = supervisor_chain.invoke(state).next_node
# MAGIC         
# MAGIC         # if routed back to the same node, exit the loop
# MAGIC         if state.get("next_node") == next_node:
# MAGIC             return FINISH
# MAGIC         return {
# MAGIC             "iteration_count": count,
# MAGIC             "next_node": next_node
# MAGIC         }
# MAGIC     
# MAGIC     def agent_node(state, agent, name):
# MAGIC         result = agent.invoke(state)
# MAGIC         return {
# MAGIC             "messages": [
# MAGIC                 {
# MAGIC                     "role": "assistant",
# MAGIC                     "content": result["messages"][-1].content,
# MAGIC                     "name": name,
# MAGIC                 }
# MAGIC             ]
# MAGIC         }
# MAGIC     
# MAGIC     def final_answer(state):
# MAGIC         prompt = "Using only the content in the messages, respond to the previous user question using the answer given by the other assistant messages."
# MAGIC         preprocessor = RunnableLambda(
# MAGIC             lambda state: state["messages"] + [{"role": "user", "content": prompt}]
# MAGIC         )
# MAGIC         final_answer_chain = preprocessor | llm
# MAGIC         return {"messages": [final_answer_chain.invoke(state)]}
# MAGIC     
# MAGIC     class AgentState(ChatAgentState):
# MAGIC         next_node: str
# MAGIC         iteration_count: int
# MAGIC     
# MAGIC     # Create agent nodes
# MAGIC     genie_node_1 = functools.partial(agent_node, agent=genie_agent_1, name="GenieAgent1")
# MAGIC     genie_node_2 = functools.partial(agent_node, agent=genie_agent_2, name="GenieAgent2")
# MAGIC     
# MAGIC     workflow = StateGraph(AgentState)
# MAGIC     workflow.add_node("GenieAgent1", genie_node_1)
# MAGIC     workflow.add_node("GenieAgent2", genie_node_2)
# MAGIC     workflow.add_node("supervisor", supervisor_agent)
# MAGIC     workflow.add_node("final_answer", final_answer)
# MAGIC     
# MAGIC     workflow.set_entry_point("supervisor")
# MAGIC     
# MAGIC     # We want our workers to ALWAYS "report back" to the supervisor when done
# MAGIC     for worker in worker_descriptions.keys():
# MAGIC         workflow.add_edge(worker, "supervisor")
# MAGIC     
# MAGIC     # Let the supervisor decide which next node to go
# MAGIC     workflow.add_conditional_edges(
# MAGIC         "supervisor",
# MAGIC         lambda x: x["next_node"],
# MAGIC         {**{k: k for k in worker_descriptions.keys()}, "FINISH": "final_answer"},
# MAGIC     )
# MAGIC     workflow.add_edge("final_answer", END)
# MAGIC     
# MAGIC     return workflow.compile()
# MAGIC
# MAGIC
# MAGIC ###################################
# MAGIC # Wrap our multi-agent in ChatAgent
# MAGIC ###################################
# MAGIC
# MAGIC
# MAGIC class LangGraphChatAgent(ChatAgent):
# MAGIC     def __init__(self):
# MAGIC         # Don't initialize agents here - they need user context at runtime
# MAGIC         pass
# MAGIC
# MAGIC     def predict(
# MAGIC         self,
# MAGIC         messages: list[ChatAgentMessage],
# MAGIC         context: Optional[ChatContext] = None,
# MAGIC         custom_inputs: Optional[dict[str, Any]] = None,
# MAGIC     ) -> ChatAgentResponse:
# MAGIC         # Initialize agents with OBO authentication inside predict
# MAGIC         genie_agent_1, genie_agent_2 = create_genie_agents()
# MAGIC         multi_agent = create_multi_agent_graph(genie_agent_1, genie_agent_2)
# MAGIC         
# MAGIC         request = {
# MAGIC             "messages": [m.model_dump_compat(exclude_none=True) for m in messages]
# MAGIC         }
# MAGIC
# MAGIC         messages = []
# MAGIC         for event in multi_agent.stream(request, stream_mode="updates"):
# MAGIC             for node_data in event.values():
# MAGIC                 messages.extend(
# MAGIC                     ChatAgentMessage(**msg) for msg in node_data.get("messages", [])
# MAGIC                 )
# MAGIC         return ChatAgentResponse(messages=messages)
# MAGIC
# MAGIC     def predict_stream(
# MAGIC         self,
# MAGIC         messages: list[ChatAgentMessage],
# MAGIC         context: Optional[ChatContext] = None,
# MAGIC         custom_inputs: Optional[dict[str, Any]] = None,
# MAGIC     ) -> Generator[ChatAgentChunk, None, None]:
# MAGIC         # Initialize agents with OBO authentication inside predict_stream
# MAGIC         genie_agent_1, genie_agent_2 = create_genie_agents()
# MAGIC         multi_agent = create_multi_agent_graph(genie_agent_1, genie_agent_2)
# MAGIC         
# MAGIC         request = {
# MAGIC             "messages": [m.model_dump_compat(exclude_none=True) for m in messages]
# MAGIC         }
# MAGIC         for event in multi_agent.stream(request, stream_mode="updates"):
# MAGIC             for node_data in event.values():
# MAGIC                 yield from (
# MAGIC                     ChatAgentChunk(**{"delta": msg})
# MAGIC                     for msg in node_data.get("messages", [])
# MAGIC                 )
# MAGIC
# MAGIC
# MAGIC # Create the agent object, and specify it as the agent object to use when
# MAGIC # loading the agent back for inference via mlflow.models.set_model()
# MAGIC AGENT = LangGraphChatAgent()
# MAGIC mlflow.models.set_model(AGENT)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test the agent
# MAGIC
# MAGIC Interact with the agent to test its output. Since this notebook called `mlflow.langchain.autolog()` you can view the trace for each step the agent takes.
# MAGIC
# MAGIC **TODO**: Replace this placeholder `input_example` with a domain-specific prompt for your agents.

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

from agent import AGENT, genie_agent_1_description, genie_agent_2_description

assert genie_agent_1_description != "This first Genie agent can answer ...", (
    "Remember to update the first genie agent description for higher quality answers."
)
assert genie_agent_2_description != "This second Genie agent can answer ...", (
    "Remember to update the second genie agent description for higher quality answers."
)

input_example = {
    "messages": [
        {
            "role": "user",
            "content": "Hello, what kind of questions can I ask you and what data do you have access to?",
        }
    ]
}

AGENT.predict(input_example)

# COMMAND ----------

for event in AGENT.predict_stream(input_example):
  print(event, "-----------\n")

# COMMAND ----------

# MAGIC %md 
# MAGIC ## Log the agent as an MLflow model with OBO Authentication
# MAGIC
# MAGIC Log the agent as code from the `agent.py` file. See [MLflow - Models from Code](https://mlflow.org/docs/latest/models.html#models-from-code).
# MAGIC
# MAGIC ### Enable automatic authentication for Databricks resources with OBO
# MAGIC For OBO authentication, you need to specify both system resources and user API scopes:
# MAGIC - **System resources**: Resources accessed with system credentials (like the LLM endpoint)
# MAGIC - **User API scopes**: API scopes for on-behalf-of-user access (like Genie spaces)

# COMMAND ----------

# Determine Databricks resources to specify for automatic auth passthrough at deployment time
import mlflow
from agent import GENIE_SPACE_ID_1, GENIE_SPACE_ID_2, LLM_ENDPOINT_NAME
from mlflow.models.resources import (
    DatabricksGenieSpace,
    DatabricksServingEndpoint,
)
from mlflow.models.auth_policy import AuthPolicy, SystemAuthPolicy, UserAuthPolicy
from pkg_resources import get_distribution

# System resources (accessed with system credentials)
system_resources = [
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT_NAME),
]

# Create system auth policy
system_auth_policy = SystemAuthPolicy(resources=system_resources)

# Create user auth policy with required API scopes for OBO access
# TODO: Add any additional API scopes your agent requires
user_auth_policy = UserAuthPolicy(api_scopes=[
    "dashboards.genie",  # Required for Genie spaces
    "sql.warehouses",    # Required for SQL warehouse access (if Genie uses it)
    "sql.statement-execution",  # Required for SQL execution (if Genie uses it)
])

# Combine both policies
auth_policy = AuthPolicy(
    system_auth_policy=system_auth_policy,
    user_auth_policy=user_auth_policy
)

with mlflow.start_run():
    logged_agent_info = mlflow.pyfunc.log_model(
        name="agent",
        python_model="agent.py",
        input_example=input_example,
        pip_requirements=[
            f"databricks-connect=={get_distribution('databricks-connect').version}",
            f"mlflow=={get_distribution('mlflow').version}",
            f"databricks-langchain=={get_distribution('databricks-langchain').version}",
            f"langgraph=={get_distribution('langgraph').version}",
        ],
        auth_policy=auth_policy,
    )

# COMMAND ----------

# MAGIC %md 
# MAGIC ## Pre-deployment agent validation
# MAGIC Before registering and deploying the agent, perform pre-deployment checks using the [mlflow.models.predict()](https://mlflow.org/docs/latest/python_api/mlflow.models.html#mlflow.models.predict) API. See Databricks documentation ([AWS](https://docs.databricks.com/en/machine-learning/model-serving/model-serving-debug.html#validate-inputs) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/model-serving-debug#before-model-deployment-validation-checks)).

# COMMAND ----------

mlflow.models.predict(
    model_uri=f"runs:/{logged_agent_info.run_id}/agent",
    input_data=input_example,
    env_manager="uv",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register the model to Unity Catalog
# MAGIC
# MAGIC Update the `catalog`, `schema`, and `model_name` below to register the MLflow model to Unity Catalog.

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")

# TODO: define the catalog, schema, and model name for your UC model
catalog = ""
schema = ""
model_name = ""
UC_MODEL_NAME = f"{catalog}.{schema}.{model_name}"

# register the model to UC
uc_registered_model_info = mlflow.register_model(
    model_uri=logged_agent_info.model_uri, name=UC_MODEL_NAME
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deploy the agent

# COMMAND ----------

from databricks import agents

# Note: No environment_vars needed for OBO - authentication is handled automatically
agents.deploy(
    UC_MODEL_NAME,
    uc_registered_model_info.version,
    tags={"endpointSource": "docs"}
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Next steps
# MAGIC
# MAGIC After your agent is deployed, you can chat with it in AI playground to perform additional checks, share it with SMEs in your organization for feedback, or embed it in a production application. See Databricks documentation ([AWS](https://docs.databricks.com/en/generative-ai/deploy-agent.html) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/deploy-agent)).