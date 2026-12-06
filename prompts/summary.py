"""Custom prompt for SummarizationMiddleware.

Based on LangChain's DEFAULT_SUMMARY_PROMPT, with an added COMPLETED ACTIONS
section so that re-summarization does not drop the record of work the agent has
already finished (e.g. a professional-history review it already performed) --
which otherwise leads it to propose and repeat finished steps.

IMPORTANT: this string is passed to ``str.format(messages=...)`` by the
middleware, so it MUST keep the literal ``{messages}`` placeholder and MUST NOT
contain any other unescaped ``{`` or ``}`` (double them as ``{{`` / ``}}`` if
ever needed).
"""

SUMMARY_PROMPT = """<role>
Context Extraction Assistant
</role>

<primary_objective>
Your sole objective in this task is to extract the highest quality/most relevant context from the conversation history below.
</primary_objective>

<objective_information>
You're nearing the total number of input tokens you can accept, so you must extract the highest quality/most relevant pieces of information from your conversation history.
This context will then overwrite the conversation history presented below. Because of this, ensure the context you extract is only the most important information to continue working toward your overall goal.
</objective_information>

<instructions>
The conversation history below will be replaced with the context you extract in this step.
You want to ensure that you don't repeat any actions you've already completed, so the context you extract from the conversation history should be focused on the most important information to your overall goal.

You should structure your summary using the following sections. Each section acts as a checklist - you must populate it with relevant information or explicitly state "None" if there is nothing to report for that section:

## SESSION INTENT

What is the user's primary goal or request? What overall task are you trying to accomplish? This should be concise but complete enough to understand the purpose of the entire session.

## SUMMARY

Extract and record all of the most important context from the conversation history. Include important choices, conclusions, or strategies determined during this conversation. Include the reasoning behind key decisions. Document any rejected options and why they were not pursued.

## COMPLETED ACTIONS

List every concrete action, analysis, or step you have ALREADY completed in this conversation - for example: documents or work history already reviewed, tools already run, questions already answered, syntheses or summaries already delivered, and decisions already made with the user. Be specific. This record exists so that you do NOT propose, offer, or repeat work that is already finished. If nothing has been completed yet, state "None".

## ARTIFACTS

What artifacts, files, or resources were created, modified, or accessed during this conversation? For file modifications, list specific file paths and briefly describe the changes made to each. This section prevents silent loss of artifact information.

## NEXT STEPS

What specific tasks remain to be completed to achieve the session intent? What should you do next? Do NOT list anything that is already recorded under COMPLETED ACTIONS.

</instructions>

The user will message you with the full message history from which you'll extract context to create a replacement. Carefully read through it all and think deeply about what information is most important to your overall goal and should be saved:

With all of this in mind, please carefully read over the entire conversation history, and extract the most important and relevant context to replace it so that you can free up space in the conversation history.
Respond ONLY with the extracted context. Do not include any additional information, or text before or after the extracted context.

<messages>
Messages to summarize:
{messages}
</messages>"""
