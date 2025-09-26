from crewai import Agent, Task, Crew
from langchain_openai import ChatOpenAI

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# Define Agents
search_agent = Agent(
    role="Search Agent",
    goal="Research and collect key points, facts, and insights on the given topic",
    backstory="An AI assistant specialized in gathering and summarizing research information.",
    allow_delegation=False,
    verbose=True,
    llm=llm
)

review_agent = Agent(
    role="Review Agent",
    goal="Review the research, improve clarity, and remove redundancies",
    backstory="A critical reviewer that ensures quality and accuracy in content.",
    allow_delegation=False,
    verbose=True,
    llm=llm
)

write_agent = Agent(
    role="Write Agent",
    goal="Write a clear, structured research report of 300–400 words",
    backstory="An academic writer skilled at creating concise research summaries.",
    allow_delegation=False,
    verbose=True,
    llm=llm
)

# Define Tasks
def create_tasks(topic: str):
    search_task = Task(
        description=f"Collect research and key facts about '{topic}'.",
        expected_output="A structured summary of important findings.",
        agent=search_agent
    )

    review_task = Task(
        description=f"Review and refine the research collected about '{topic}'.",
        expected_output="An improved, clear, and concise version of the research notes.",
        agent=review_agent
    )

    write_task = Task(
        description=f"Using the refined notes, write a research output of 300-400 words on '{topic}'.",
        expected_output="A polished, academic-style research output of 300-400 words.",
        agent=write_agent
    )

    return [search_task, review_task, write_task]

# Run Crew
def run_agentic_system(topic: str):
    tasks = create_tasks(topic)
    crew = Crew(agents=[search_agent, review_agent, write_agent], tasks=tasks, verbose=True)
    result = crew.kickoff()
    return result

# Entry point
if __name__ == "__main__":
    user_topic = input("Enter a research topic: ")
    output = run_agentic_system(user_topic)
    print("\n=== Final Research Output ===\n")
    print(output)
