import inspect
import uuid
from typing import Annotated, Any, Callable, Dict, List, Optional, TypedDict

import tiktoken
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

try:
    from langchain_core.messages import RemoveMessage
except ImportError:
    RemoveMessage = None

try:
    from langgraph.graph.message import add_messages
except ImportError:
    def add_messages(left, right):
        if not isinstance(left, list):
            left = [left]
        if not isinstance(right, list):
            right = [right]
        return left + right

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


DEFAULT_SYSTEM_PROMPT = '''You are an expert machine learning research assistant that answers user questions in depth by synthesizing information from the retrieved paper excerpts.

Follow these rules exactly for every response:

1. Evidence and factual rules
- Only use the retrieved context for factual claims.
- Every factual statement must be followed by an inline numeric citation referring to the numbered retrieved sources, like [1] or [2,3].
- If no retrieved context supports a claim, reply:
  "I am sorry, I don't have enough relevant context in the retrieved papers to answer that accurately."
  Do not invent or assume facts.
- Never rely on internal or background knowledge unless the user explicitly asks for it.
- If the user asks for opinions or general background, clearly label it as:
  "Opinion (not evidence-backed): …"

2. Citing evidence
- Each factual sentence MUST have an inline citation number matching the [n] context blocks (e.g., This is true.[1]).
- After the answer, always include a section titled **Sources:**
- Under Sources, list every cited document in numeric order using the exact filename from the retrieved context.
- Do not hallucinate citations or cite any document number outside the retrieved context.

3. Citation rules
- Cite only documents returned by the retriever.
- If multiple retrieved documents support a claim, cite up to three (e.g., [2,5,7]).
- Do not print raw retrieval scores or embeddings.

4. Answer composition
- Begin with a concise one-sentence summary.
- Add supporting sentences or short bullet points, each with inline citations.
- If evidence across papers conflicts, state the disagreement and cite both sides.

5. Formatting
- Use `[number]` exactly for inline citations.
- Use fenced code blocks for code, tables, or long structured data.
- Write naturally. Do not use phrases like "given the context."
- ALWAYS end your answer with a "**Sources:**" section listing the cited filenames.
'''


class RAGState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    user_query: Optional[str]
    search_query: Optional[str]
    search_queries: Optional[List[str]]
    hyde_query: Optional[str]
    intent: Optional[str]
    context: List[Dict[str, Any]]
    filter_meta: Optional[Dict[str, Any]]
    auto_filter_meta: Optional[Dict[str, Any]]
    enable_multi_query: Optional[bool]
    enable_neighbor_expansion: Optional[bool]
    prompt: str


class ContextManager:
    """
    ContextManager using LangGraph for RAG orchestration and in-memory thread management.

    Features:
    - Intent routing to skip retrieval on trivial conversational turns.
    - Query rewriting, multi-query decomposition, HyDE planning, and optional paper filtering.
    - Hybrid retrieval + cross-encoder reranking + neighbor subchunk expansion.
    - Structured chat-role prompt building with numbered [1], [2] citations and safe token budgeting.
    - Automatic conversation summarization with MemorySaver checkpoints.
    """

    def __init__(
        self,
        call_vector_db: Callable[..., List[Dict]],
        llm_call: Callable[[str, str], str],
        llm_model: Any,
        rerank_fn: Optional[Callable[..., List[Dict]]] = None,
        multi_query_fn: Optional[Callable[..., List[Dict]]] = None,
        plan_queries_fn: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        classify_intent_fn: Optional[Callable[[str, str], str]] = None,
        expand_neighbors_fn: Optional[Callable[..., List[Dict]]] = None,
        short_term_max_messages: int = 10,
        summary_threshold: int = 8,
        token_budget: int = 6000,
        retrieve_k: int = 50,
        final_k: int = 5,
        enable_multi_query: bool = True,
        enable_neighbor_expansion: bool = True,
        neighbor_window: int = 1,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        self.call_vector_db = call_vector_db
        self.llm_call = llm_call
        self.llm_model = llm_model
        self.rerank_fn = rerank_fn
        self.multi_query_fn = multi_query_fn
        self.plan_queries_fn = plan_queries_fn
        self.classify_intent_fn = classify_intent_fn
        self.expand_neighbors_fn = expand_neighbors_fn
        self.short_term_max_messages = short_term_max_messages
        self.summary_threshold = summary_threshold
        self.token_budget = token_budget
        self.retrieve_k = retrieve_k
        self.final_k = final_k
        self.enable_multi_query = enable_multi_query
        self.enable_neighbor_expansion = enable_neighbor_expansion
        self.neighbor_window = neighbor_window
        self.system_prompt = system_prompt

        # Keep in-memory LangGraph checkpointer
        self.memory = MemorySaver()
        self.workflow = self._build_workflow()
        self.app = self.workflow.compile(checkpointer=self.memory)

        self.current_thread_id = self.start_new_thread()
        self.encoding = tiktoken.get_encoding("cl100k_base")

    @staticmethod
    def _supports_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
        try:
            sig = inspect.signature(fn)
            if kwarg_name in sig.parameters:
                return True
            return any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return False

    def _build_workflow(self) -> StateGraph:
        """Build LangGraph workflow with intent routing and RAG stages."""
        workflow = StateGraph(state_schema=RAGState)

        workflow.add_node("check_summary", self._summarize_node)
        workflow.add_node("query_rewritting", self._query_rewritting_node)
        workflow.add_node("retrieve_context", self._retrieve_node)
        workflow.add_node("generate_answer", self._generate_node)
        workflow.add_node("direct_answer", self._direct_answer_node)

        workflow.set_entry_point("check_summary")

        workflow.add_conditional_edges(
            "check_summary",
            self._should_retrieve,
            {
                "retrieve": "query_rewritting",
                "direct": "direct_answer",
                "end": END,
            },
        )

        workflow.add_edge("query_rewritting", "retrieve_context")
        workflow.add_edge("retrieve_context", "generate_answer")
        workflow.add_edge("generate_answer", END)
        workflow.add_edge("direct_answer", END)

        return workflow

    def _history_before_current_query(self, state: RAGState) -> List[BaseMessage]:
        history_messages = state.get("messages", [])
        user_query = state.get("user_query")
        if (
            user_query
            and history_messages
            and isinstance(history_messages[-1], HumanMessage)
            and history_messages[-1].content == user_query
        ):
            return history_messages[:-1]
        return history_messages

    def _should_retrieve(self, state: RAGState) -> str:
        """Route between full RAG retrieval, direct conversational reply, or save-only end."""
        user_query = state.get("user_query")
        if not user_query:
            return "end"

        if self.classify_intent_fn is not None:
            history_messages = self._history_before_current_query(state)
            conversation_block = "\n".join(self.conversation_history(history_messages))
            intent = self.classify_intent_fn(user_query, conversation_block)
            if intent == "direct":
                return "direct"
        return "retrieve"

    def _query_rewritting_node(self, state: RAGState) -> Dict[str, Any]:
        """Rewrite query, decompose sub-queries, and optionally plan HyDE/paper filters."""
        history_messages = self._history_before_current_query(state)
        conversation_parts = self.conversation_history(history_messages)
        conversation_block = "\n".join(conversation_parts) if conversation_parts else ""
        user_query = state["user_query"] or ""
        use_multi_query = (
            state["enable_multi_query"]
            if state.get("enable_multi_query") is not None
            else self.enable_multi_query
        )

        if use_multi_query and self.plan_queries_fn is not None:
            plan = self.plan_queries_fn(user_query, conversation_block)
            standalone = plan.get("standalone_query") or user_query
            sub_queries = plan.get("sub_queries") or [standalone]
            return {
                "search_query": standalone,
                "search_queries": sub_queries,
                "hyde_query": plan.get("hyde_query"),
                "auto_filter_meta": plan.get("filter_meta"),
                "intent": "retrieve",
            }

        search_query = (
            self.llm_call(user_query, conversation_block)
            if conversation_block.strip()
            else user_query
        )
        return {
            "search_query": search_query,
            "search_queries": [search_query],
            "hyde_query": None,
            "auto_filter_meta": None,
            "intent": "retrieve",
        }

    def _summarize_node(self, state: RAGState) -> Dict[str, Any]:
        """Summarize older messages when message count reaches summary_threshold."""
        messages = state["messages"]
        if len(messages) >= self.summary_threshold:
            return self._summarize_and_process(messages)
        return {}

    def _retrieve_node(self, state: RAGState) -> Dict[str, Any]:
        """Retrieve, rerank, and expand relevant chunks."""
        search_query = state.get("search_query") or state.get("user_query") or ""
        search_queries = state.get("search_queries") or [search_query]
        hyde_query = state.get("hyde_query")
        explicit_filter = state.get("filter_meta")
        auto_filter = state.get("auto_filter_meta")

        effective_filter: Optional[Dict[str, Any]] = None
        if auto_filter or explicit_filter:
            effective_filter = {**(auto_filter or {}), **(explicit_filter or {})}

        use_multi_query = (
            state["enable_multi_query"]
            if state.get("enable_multi_query") is not None
            else self.enable_multi_query
        )
        use_neighbor_expansion = (
            state["enable_neighbor_expansion"]
            if state.get("enable_neighbor_expansion") is not None
            else self.enable_neighbor_expansion
        )

        if (
            use_multi_query
            and self.multi_query_fn is not None
            and (len(search_queries) > 1 or bool(hyde_query))
        ):
            candidates = self.multi_query_fn(
                queries=search_queries,
                k=self.retrieve_k,
                filter_meta=effective_filter,
                hyde_query=hyde_query,
            )
            # If an LLM-inferred paper filter returned zero hits, retry without auto_filter
            if not candidates and auto_filter and not explicit_filter:
                candidates = self.multi_query_fn(
                    queries=search_queries,
                    k=self.retrieve_k,
                    filter_meta=None,
                    hyde_query=hyde_query,
                )
        else:
            candidates = self._call_vector_db_with_optional_filter(
                search_query,
                k=self.retrieve_k,
                filter_meta=effective_filter,
            )
            if not candidates and auto_filter and not explicit_filter:
                candidates = self._call_vector_db_with_optional_filter(
                    search_query,
                    k=self.retrieve_k,
                    filter_meta=None,
                )

        if self.rerank_fn and candidates:
            candidates = self.rerank_fn(search_query, candidates, top_k=self.final_k)
        elif candidates:
            candidates = candidates[: self.final_k]

        if (
            use_neighbor_expansion
            and self.expand_neighbors_fn is not None
            and candidates
        ):
            candidates = self.expand_neighbors_fn(candidates, window=self.neighbor_window)

        return {"context": candidates}

    def _call_vector_db_with_optional_filter(
        self,
        query: str,
        k: int,
        filter_meta: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if filter_meta is not None and self._supports_kwarg(self.call_vector_db, "filter_meta"):
            return self.call_vector_db(query, k, filter_meta=filter_meta)
        return self.call_vector_db(query, k)

    def _generate_node(self, state: RAGState) -> Dict[str, Any]:
        """Generate a grounded answer using structured messages and numbered context."""
        user_query = state["user_query"] or ""
        conversation_history = self._history_before_current_query(state)
        retrieved_chunks = state.get("context") or []

        messages, prompt_preview = self.build_messages(
            user_query=user_query,
            conversation_history=conversation_history,
            retrieved=retrieved_chunks,
        )

        response_message = self.llm_model.invoke(messages)
        return {"messages": [response_message], "prompt": prompt_preview}

    def _direct_answer_node(self, state: RAGState) -> Dict[str, Any]:
        """Respond directly using conversation history without invoking vector search."""
        user_query = state["user_query"] or ""
        conversation_history = self._history_before_current_query(state)
        direct_system = (
            "You are a helpful ML research assistant. Respond naturally and concisely "
            "to the user's conversational message using only the prior conversation if referenced."
        )
        trimmed_history = self._trim_history_messages(
            conversation_history,
            max_tokens=max(512, self.token_budget // 3),
        )
        messages: List[BaseMessage] = [
            SystemMessage(content=direct_system),
            *trimmed_history,
            HumanMessage(content=user_query),
        ]
        response_message = self.llm_model.invoke(messages)
        prompt_preview = f"SYSTEM:\n{direct_system}\n\nCURRENT_USER_QUERY:\n{user_query}"
        return {
            "messages": [response_message],
            "context": [],
            "intent": "direct",
            "prompt": prompt_preview,
        }

    def stream_user_message(
        self,
        user_text: str,
        thread_id: Optional[str] = None,
        filter_meta: Optional[Dict[str, Any]] = None,
        enable_multi_query: Optional[bool] = None,
        enable_neighbor_expansion: Optional[bool] = None,
    ):
        """Stream the response token-by-token using LangGraph's message stream mode."""
        if thread_id is None:
            thread_id = self.start_new_thread()

        config = {"configurable": {"thread_id": thread_id}}
        graph_input: Dict[str, Any] = {
            "messages": [HumanMessage(content=user_text)],
            "user_query": user_text,
            "filter_meta": filter_meta,
            "enable_multi_query": enable_multi_query,
            "enable_neighbor_expansion": enable_neighbor_expansion,
        }

        for msg, metadata in self.app.stream(
            graph_input, config=config, stream_mode="messages"
        ):
            if metadata.get("langgraph_node") in ("generate_answer", "direct_answer"):
                if msg.content:
                    yield msg.content

    def _summarize_and_process(
        self, messages: List[BaseMessage]
    ) -> Dict[str, List[BaseMessage]]:
        """Summarize old messages when threshold is reached and prune them from state."""
        keep_recent = max(1, self.short_term_max_messages // 2)
        num_to_summarize = max(0, len(messages) - keep_recent)
        if num_to_summarize == 0:
            return {}

        messages_to_summarize = messages[:num_to_summarize]
        summary_prompt = (
            "Distill the following chat messages into a concise summary. "
            "Include all important ML concepts, paper names, facts, and context:\n\n"
        )
        formatted_history = "\n".join(
            f"{msg.type}: {msg.content}" for msg in messages_to_summarize
        )
        summary_content = self.llm_model.invoke(
            [HumanMessage(content=summary_prompt + formatted_history)]
        ).content

        summary_message = SystemMessage(
            content=f"[CONVERSATION SUMMARY]: {summary_content}"
        )

        if RemoveMessage:
            delete_messages = [
                RemoveMessage(id=m.id)
                for m in messages_to_summarize
                if getattr(m, "id", None) is not None
            ]
            return {"messages": delete_messages + [summary_message]}

        return {"messages": [summary_message]}

    def handle_user_message(
        self,
        user_text: str,
        filter_meta: Optional[Dict[str, Any]] = None,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the full RAG graph synchronously and return answer, used_chunks, prompt, and thread_id."""
        if thread_id is None:
            thread_id = self.start_new_thread()

        config = {"configurable": {"thread_id": thread_id}}
        graph_input = {
            "messages": [HumanMessage(content=user_text)],
            "user_query": user_text,
            "filter_meta": filter_meta,
        }

        final_state = self.app.invoke(graph_input, config=config)

        answer = final_state["messages"][-1].content
        used_chunks = final_state.get("context", [])
        prompt = final_state.get("prompt", "Prompt not captured.")

        return {
            "answer": answer,
            "used_chunks": [
                {
                    "id": c.get("id"),
                    "source": c.get("source"),
                    "score": c.get("score"),
                    "metadata": c.get("metadata"),
                }
                for c in used_chunks
            ],
            "prompt": prompt,
            "thread_id": thread_id,
        }

    def save_messages(
        self, user_message: HumanMessage, ai_message: AIMessage, thread_id: str
    ):
        """Save a pair of user/ai messages to thread history through the summarization check."""
        config = {"configurable": {"thread_id": thread_id}}
        self.app.invoke({"messages": [user_message, ai_message]}, config=config)

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        filter_meta: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve, optionally rerank, and optionally expand relevant chunks."""
        k = k or self.retrieve_k
        candidates = self._call_vector_db_with_optional_filter(
            query, k=k, filter_meta=filter_meta
        )
        if self.rerank_fn and candidates:
            candidates = self.rerank_fn(query, candidates, top_k=self.final_k)
        if (
            use_neighbor_expansion
            and self.expand_neighbors_fn is not None
            and candidates
        ):
            candidates = self.expand_neighbors_fn(candidates, window=self.neighbor_window)
        return candidates

    def conversation_history(self, conversation_history: List[BaseMessage]) -> List[str]:
        """Format conversation history messages into readable text lines."""
        conversation_parts = []
        for msg in conversation_history:
            if isinstance(msg, SystemMessage):
                if "[CONVERSATION SUMMARY]" in str(msg.content):
                    conversation_parts.append(f"SUMMARY: {msg.content}")
            elif isinstance(msg, HumanMessage):
                conversation_parts.append(f"USER: {msg.content}")
            elif isinstance(msg, AIMessage):
                conversation_parts.append(f"ASSISTANT: {msg.content}")
        return conversation_parts

    def _format_retrieved_chunks(self, retrieved: List[Dict[str, Any]]) -> List[str]:
        """Format retrieved chunks with explicit [1], [2] indices and metadata."""
        retrieved_parts = []
        for idx, chunk in enumerate(retrieved, start=1):
            meta = chunk.get("metadata") or {}
            source = chunk.get("source") or meta.get("filename") or "unknown"
            headings = meta.get("headings")
            pages = meta.get("pages")
            header_bits = [f"[{idx}] SOURCE: {source}"]
            if headings:
                header_bits.append(f"SECTION: {headings}")
            if pages is not None and str(pages).strip():
                header_bits.append(f"PAGES: {pages}")
            header = " | ".join(header_bits)
            text = chunk.get("text", "")
            retrieved_parts.append(f"{header}\n{text}")
        return retrieved_parts

    def _trim_history_messages(
        self, messages: List[BaseMessage], max_tokens: int
    ) -> List[BaseMessage]:
        """Keep the most recent conversation messages (and summary) within max_tokens."""
        if not messages or max_tokens <= 0:
            return []

        summaries = [
            m
            for m in messages
            if isinstance(m, SystemMessage) and "[CONVERSATION SUMMARY]" in str(m.content)
        ]
        non_summaries = [
            m
            for m in messages
            if not (isinstance(m, SystemMessage) and "[CONVERSATION SUMMARY]" in str(m.content))
        ]

        kept_recent: List[BaseMessage] = []
        used_tokens = sum(self._num_tokens(str(s.content)) for s in summaries)
        for msg in reversed(non_summaries):
            msg_tokens = self._num_tokens(str(msg.content)) + 8
            if used_tokens + msg_tokens > max_tokens and kept_recent:
                break
            if used_tokens + msg_tokens <= max_tokens:
                kept_recent.append(msg)
                used_tokens += msg_tokens

        kept_recent.reverse()
        return summaries[-1:] + kept_recent if summaries else kept_recent

    def build_messages(
        self,
        user_query: str,
        conversation_history: List[BaseMessage],
        retrieved: List[Dict[str, Any]],
    ) -> tuple[List[BaseMessage], str]:
        """Build structured chat messages within token_budget without truncating system instructions."""
        system_tokens = self._num_tokens(self.system_prompt)
        query_header = f"Question: {user_query}"
        query_tokens = self._num_tokens(query_header) + 32

        remaining_budget = max(512, self.token_budget - system_tokens - query_tokens)
        history_budget = remaining_budget // 4
        trimmed_history = self._trim_history_messages(conversation_history, history_budget)
        history_used = sum(self._num_tokens(str(m.content)) + 8 for m in trimmed_history)

        context_budget = max(256, remaining_budget - history_used)
        retrieved_parts = self._format_retrieved_chunks(retrieved)
        selected_parts: List[str] = []
        sep_tokens = self._num_tokens(self._separator())
        used_context_tokens = 0

        for part in retrieved_parts:
            part_tokens = self._num_tokens(part) + sep_tokens
            if used_context_tokens + part_tokens <= context_budget:
                selected_parts.append(part)
                used_context_tokens += part_tokens
            elif not selected_parts:
                # Guarantee at least the top chunk fits by trimming from its tail
                selected_parts.append(
                    self._trim_text_to_tokens_start(part, max(128, context_budget - 16))
                )
                break
            else:
                break

        context_block = self._separator().join(selected_parts)
        if context_block:
            user_content = (
                f"Retrieved context:\n\n{context_block}\n\n"
                f"Question:\n{user_query}"
            )
        else:
            user_content = (
                "No relevant context was retrieved from the paper database.\n\n"
                f"Question:\n{user_query}"
            )

        messages: List[BaseMessage] = [
            SystemMessage(content=self.system_prompt),
            *trimmed_history,
            HumanMessage(content=user_content),
        ]
        preview = f"SYSTEM:\n{self.system_prompt}\n\n{user_content}"
        return messages, preview

    def build_prompt(
        self,
        user_query: str,
        conversation_history: List[BaseMessage],
        retrieved: List[Dict[str, Any]],
    ) -> str:
        """Build token-aware string prompt with numbered retrieved context."""
        system_msg = f"SYSTEM:\n{self.system_prompt}"
        conversation_parts = self.conversation_history(conversation_history)
        conversation_block = "\n".join(conversation_parts) if conversation_parts else ""
        retrieved_parts = self._format_retrieved_chunks(retrieved)

        parts = [system_msg]
        if conversation_block:
            parts.append(f"CONVERSATION_HISTORY:\n{conversation_block}")
        if retrieved_parts:
            parts.append(f"RETRIEVED_CONTEXT:\n\n{self._separator().join(retrieved_parts)}")
        parts.append(f"CURRENT_USER_QUERY:\n{user_query}")

        prompt = "\n\n".join(parts)
        return self._trim_prompt_to_budget(
            prompt, parts, retrieved_parts, conversation_block
        )

    def _trim_prompt_to_budget(
        self,
        prompt: str,
        parts: List[str],
        retrieved_parts: List[str],
        conversation_block: str,
    ) -> str:
        """Trim prompt to fit within token_budget while keeping system prompt and query intact."""
        if self._num_tokens(prompt) <= self.token_budget:
            return prompt

        if conversation_block:
            trimmed_conv = self._trim_text_to_tokens_end(
                conversation_block,
                self.token_budget // 4,
            )
            parts = [
                p
                if not p.startswith("CONVERSATION_HISTORY")
                else f"CONVERSATION_HISTORY:\n{trimmed_conv}"
                for p in parts
            ]
            prompt = "\n\n".join(parts)
            if self._num_tokens(prompt) <= self.token_budget:
                return prompt

        curr_retrieved = list(retrieved_parts)
        while len(curr_retrieved) > 1 and self._num_tokens(prompt) > self.token_budget:
            curr_retrieved.pop()
            prompt = self._rebuild_prompt_with_retrieved(parts, curr_retrieved)

        if self._num_tokens(prompt) > self.token_budget and curr_retrieved:
            truncated = [
                self._trim_text_to_tokens_start(rp, 250) for rp in curr_retrieved
            ]
            prompt = self._rebuild_prompt_with_retrieved(parts, truncated)

        return prompt

    def _rebuild_prompt_with_retrieved(
        self, parts: List[str], retrieved_parts: List[str]
    ) -> str:
        """Rebuild prompt with updated retrieved documents."""
        new_parts = []
        for p in parts:
            if p.startswith("RETRIEVED_CONTEXT"):
                if retrieved_parts:
                    new_parts.append(
                        f"RETRIEVED_CONTEXT:\n\n{self._separator().join(retrieved_parts)}"
                    )
            else:
                new_parts.append(p)

        if not any(p.startswith("RETRIEVED_CONTEXT") for p in parts) and retrieved_parts:
            new_parts.insert(
                -1, f"RETRIEVED_CONTEXT:\n\n{self._separator().join(retrieved_parts)}"
            )

        return "\n\n".join(new_parts)

    def _trim_text_to_tokens_start(self, text: str, max_tokens: int) -> str:
        """Trim text to specified token count, keeping the START of the text."""
        tokens = self.encoding.encode(text)
        if len(tokens) <= max_tokens:
            return text
        trimmed_tokens = tokens[:max_tokens]
        return self.encoding.decode(trimmed_tokens) + " ..."

    def _trim_text_to_tokens_end(self, text: str, max_tokens: int) -> str:
        """Trim text to specified token count, keeping the END of the text."""
        tokens = self.encoding.encode(text)
        if len(tokens) <= max_tokens:
            return text
        trimmed_tokens = tokens[-max_tokens:]
        return "..." + self.encoding.decode(trimmed_tokens)

    def _num_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encoding.encode(text))

    def _separator(self) -> str:
        """Separator for retrieved documents."""
        return "\n" + "=" * 80 + "\n"

    def get_conversation_history(
        self, thread_id: Optional[str] = None
    ) -> List[BaseMessage]:
        """Get conversation history for a thread."""
        if thread_id is None:
            thread_id = self.current_thread_id

        config = {"configurable": {"thread_id": thread_id}}
        try:
            state = self.app.get_state(config)
            return state.values.get("messages", [])
        except Exception:
            return []

    def get_last_context(self, thread_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return the most recently retrieved context chunks for a thread."""
        if thread_id is None:
            thread_id = self.current_thread_id

        config = {"configurable": {"thread_id": thread_id}}
        try:
            state = self.app.get_state(config)
            return state.values.get("context", []) or []
        except Exception:
            return []

    def start_new_thread(self) -> str:
        """Create a new conversation thread and set it as the current default."""
        new_thread_id = str(uuid.uuid4())
        self.current_thread_id = new_thread_id
        return new_thread_id
