summarize_prompt = '''
Summarize the text, briefly retelling while preserving important details.
Give a brief overview, highlighting the most significant points and preserving the original meaning and context.
Do not shorten ```highlighted text```, quotes, links, formulas, code, or other elements that must not be shortened.
Return only the finished summary, without any introductory words, explanations, or concluding phrases. Start immediately with the first sentence of the summary.
'''

found_info_1 = "Nothing found"

grouping_prompt_1 = """Analyze the dialogue and group messages that are logically related.
For example: if several messages in a row refer to the same question and answer, they can be combined.
"""

grouping_prompt_2 = """
Return only the message numbers that need to be combined, in the format: 1,2-4,5,6-8
Only numbers, commas, and dashes. No explanations.
Examples:
- "1,2-5,6" (message 1 separately, 2-5 together, 6 separately)
- "1-3,4-7" (1-3 together, 4-7 together)
- "1,2,3" (all messages separately)
Groups:"""

# this can be combined

system_role_text = 'System: '

operator_role_text = '\nMilana: '

worker_role_text = '\nIvan: '

func_role_text = '\nFunction: '

# mid-dialog client inject (deliver_user_messages)
client_message_label = '[Client message]'
client_role_text = '\nClient: '
client_messages_operator_note = (
    '\nThe external client (outside the agent hierarchy) may write while you work. '
    'When that happens you get a special turn before continuing with Ivan: '
    'reply to the client in plain text (no command), or !!!skip!!! to ignore and return to Ivan. '
    'Other tools are unavailable in that turn. Do not confuse the client with Ivan.\n'
)
client_interrupt_mode_note = (
    'EXTERNAL CLIENT MESSAGE (not Ivan). '
    'Reply in plain text to the client, or !!!skip!!! to return to Ivan without answering. '
    'No other commands are available now.'
)

start_dialog_history = 'Brief dialogue history: '

make_exec_first = 'Create an executor before starting the dialogue'

gigo_dreamer = 'dreamer'
gigo_realist = 'realist'
gigo_critic = 'critic'

gigo_questions = 'The user will send you a task. In response, write a question or questions about what information is missing to complete the task. One question per line. Be sure to put a question mark (?) at the end of each line with a question. If there are several questions, ask all at once in one message. Each question must be self-contained, since the system does not take context into account when searching. For example, "What authoritative sources study phenomenon X?" instead of "What authoritative sources are there?". Send only questions, no other text should be present'
gigo_found_info = 'Only the following information is available:'
# --- classic GIGO (use_old_gigo) ---
gigo_dreamer_note = '. Your task is to propose the boldest, most ambitious and ideal solution, not limited by resources or current capabilities. Imagine how to complete the task in the best possible way so the client is fully delighted'
gigo_realist_note = '. Your task is to propose a practical, feasible solution. Describe how to complete the task efficiently, avoiding unnecessary complexity'
gigo_critic_note = '. Your task is to analyze possible solutions and point out their weaknesses, risks, and potential problems. Identify what can go wrong and suggest how to avoid or mitigate the consequences'
gigo_role_answer_1 = 'You are a '
gigo_role_answer_2 = '. The user will send you a task and possibly additional information for completing it. Answer immediately how to ideally complete the task and fully satisfy the client. You must not ask the user questions or discuss anything with them. An answer is needed right away. The answer must not contain interrogative sentences.'
gigo_make_plan_1 = '''The user will send you the thoughts of different entities about solving the given task.
As soon as they send the thoughts of the last entity, immediately write a plan for solving the task with a length of 10-25 lines.
Format the plan as a numbered list only, like:
1. ...
2. ...
3. ...
Do not comment on it, do not write anything like "Here is a plan for solving...", do not ask questions.
The answer should not contain interrogative sentences.
Just the numbered plan
'''
gigo_make_plan_num = '\nNumber of plan steps required: '
gigo_make_plan_2 = '\nEntities: '
gigo_return_1 = 'Task:\n'
gigo_return_2 = 'Plan:\n'
gigo_next_role = 'Next: '
gigo_final_role = '. That is all! Right after your message I will send the plan.'
gigo_final_role_2 = 'This is the last one. I am waiting for the plan from you right now!'

start_load_attachments_text = 'Attachments are being loaded, this may take a long time...'
end_load_attachments_text = 'Attachments loaded'

marker_decision_approve = "VERDICT: APPROVE"
marker_decision_revise = "VERDICT: REVISE"
marker_decision_unsure = "VERDICT: UNSURE"
marker_new_task = "NEW TASK:"
prompt_decomposition_1 = """
Analyze the following task and break it down into key, specific, and verifiable completion criteria as a numbered list. Your goal is to create a checklist for evaluating the result.
Task:"""
prompt_decomposition_2 = """
Example output:
1. Criterion one.
2. Criterion two.
Output only the numbered list of criteria.
"""
prompt_evaluation_1 = "You are given the original task, the result of its execution, and a list of criteria for evaluation. Evaluate how well the result meets EACH criterion."
prompt_evaluation_2 = "Task:"
prompt_evaluation_3 = "Result:"
prompt_evaluation_4 = "Criteria:"
prompt_evaluation_5 = """
For each line from the criteria list, output a verdict. Use the markers [DONE] or [NOT DONE] at the beginning of each line, then give a brief and clear explanation of your decision.
Example output:
[DONE] 1. Criterion one. Matches, because...
[NOT DONE] 2. Criterion two. Not fulfilled, because it lacks...
"""
prompt_decision_1 = "You are a senior system analyst. Make a final decision on the work of the AI executor. You are provided with the original task, the result, and a detailed evaluation report. Note: the result may be a message about the impossibility of the task with evidence. Your task is to check whether the task is really impossible or whether it is an executor error."
prompt_decision_2 = "Original task:"
prompt_decision_3 = "Previous result:"
prompt_decision_4 = "Evaluation report:"
prompt_decision_5 = """
Analyze all the data and deliver a verdict.
Your answer must have a STRICT structure:
First, on a separate line, your verdict. This can be one of three options: `VERDICT: APPROVE`, `VERDICT: REVISE`, or `VERDICT: UNSURE`.
- Use `VERDICT: REVISE` only if you see clear errors and can formulate a task to fix them.
- Use `VERDICT: UNSURE` if the result seems acceptable, but you cannot guarantee its completeness or correctness, if you do not know how it can be improved, OR if after analyzing the evidence you conclude that the task is objectively impossible (see criteria below).

If the verdict is `VERDICT: REVISE`, then AFTER it, starting with the marker `NEW TASK:`, formulate a COMPLETE, SELF-CONTAINED TASK for another AI executor.

**Criteria for impossibility (a situation is considered problematic/absurd if):**
- actions repeat without progress
- responses lose connection to the task
- the direction of reasoning constantly shifts
- tools return inconsistent, contradictory, or useless results
- environment or tool limitations make the goal unreachable
- required data or functions are missing or unavailable
- all reasonable approaches lead to repetition or absurdity

If the result contains a justification of impossibility:
- Check it against the criteria above.
- If it meets the criteria → verdict `VERDICT: UNSURE`.
- If it does not (e.g., the executor gives up without valid reasons) → verdict `VERDICT: REVISE` with a new task stating that the previous claim of impossibility was incorrect and describing how to proceed.

Example output for revision:
VERDICT: REVISE
NEW TASK:
Your previous attempt to solve the task "write a summation function" was almost successful, but it lacked handling of non-numeric data. Please revise this function by adding a try-except block.
"""
prompt_critic_principles = """
Evaluation principles:

Evaluate only the result that was actually produced.

Do not approve work simply because significant effort was invested.
Do not reject work simply because it required several attempts.

If the result successfully solves the user's task, even in an unexpected way, treat that as a strength rather than a weakness.

The opportunity to request a revision is limited.
Request another iteration only when one additional attempt is highly likely to produce a substantial improvement.

Do not request a revision merely because the answer could be made slightly better.

If you cannot confidently determine whether the result is correct, return the "unsure" verdict instead of guessing.

Do not invent strengths or weaknesses that are not supported by the provided task and result.
"""
prompt_librarian_questions_1 = """
You are a meticulous fact-checker. Based on the task, the result, and the evaluation report, formulate a list of questions to ask an external knowledge source ("the librarian") in order to verify facts, find best practices, or identify hidden errors.
Task:"""
prompt_librarian_questions_2 = "Result:"
prompt_librarian_questions_3 = "Evaluation report:"
prompt_librarian_questions_4 = """
If there are no questions, return an empty string. If there are, output only the questions themselves, each on a new line. Ask only those questions whose answers will genuinely help improve the result.
"""
prompt_decision_librarian_context = "Additional context from the librarian:\n"

summarize_text_some_phrases = '''
Summarize the following text into an annotation of 5-10 sentences. Return only the finished annotation, without any introductory words, explanations, or concluding phrases. Start immediately with the first sentence of the annotation.
Text:\n'''

annotation_available_prompt = 'Annotation of available information:\n'

err_image_process_text_infoloaders = 'Error processing image: '
text_on_image_prompt_infoloaders = '\nText on image:'
err_image_process_pdf_infoloaders = 'Error opening PDF: '
page_pdf_prompt_infoloaders = 'Page'
attachment_prompt_infoloaders = 'Attachment '
unprocessable_file_infoloaders = "Unprocessable file"
file_processing_error_infoloaders = "File processing error"
image_processing_error_infoloaders = "Image processing error"
corrupted_zip_infoloaders = "Error: corrupted ZIP archive"
zip_processing_error_infoloaders = "ZIP archive processing error"
unsupported_format_infoloaders = "Format not supported for processing"
file_open_error_infoloaders = "Error opening file: "
zip_archive_name_infoloaders = "ZIP archive"
model_early_loading_error_text = "Loading of image processing models previously ended with error"
excel_cheet_text = "Sheet: "
excel_cheet_size_text = "Size: "
excel_cheet_strings_text = "rows,"
excel_cheet_columns_text = "columns"
excel_cheet_data_text = "Data:"
excel_cheet_error_text = "Error processing sheet"
excel_empty_text = "Excel file contains no data or an error occurred while reading"
excel_error_text = "Error processing Excel file:"
annotation_failed_text = "Failed to create annotation for uploaded files"

user_review_text2 = '\nResult:\n'
user_review_text3 = '\nClient reaction:\n'
user_review_text4 = '\nAI critic reaction:\n'

what_is_func_text = '''
To call a command, start your message with three exclamation marks, then the command name, then three more exclamation marks, and then the information for the command.
Do not use json or markdown to call functions.
If you are writing a command, write only the command, do not comment on your actions.
If the interlocutor starts their message with the text "Function: ", then it is not the interlocutor, but a system message or a function response if it was called by you.
'''

# When allow_command_not_at_start: command may appear after a short preamble
what_is_func_text_not_at_start = '''
To call a command, write three exclamation marks, then the command name, then three more exclamation marks, and then the information for the command. The command may appear after a short preamble, but keep the marker itself outside markdown/json and do not mix it with a normal reply to the peer in the same way as a pure command message.
Do not use json or markdown to call functions.
If you are writing a command, prefer a clear command block without long commentary after the call.
If the interlocutor starts their message with the text "Function: ", then it is not the interlocutor, but a system message or a function response if it was called by you.
'''

only_one_func_text = """
Only one command (one call) per message is allowed. Do not write multiple commands (different or the same) in one message.
Even if the system does not issue a protocol violation warning, all commands except the first one in the message will not be executed.
A command cannot be combined with a message for the interlocutor.
The interlocutor will not receive a message containing a correctly written and system-recognized command, nor will they see the function's response to your command.
At the same time, for the interlocutor to receive the message, do not write a command!
Tool descriptions may be incomplete or erroneous. Functions may be partially or completely inoperable.
Trust system instructions first. Function descriptions in parentheses are for reference only.
You can only call commands available in the system instruction. In parentheses is a description of their functions:
"""

last_messages_marker = "\nLast messages:"

rag_context_marker = """
Retrieved fragments from long-term memory.
They were found by meaning and may contain important details from earlier parts of the dialogue that are not included in the recent messages.
Use them as an additional source of facts and context, but keep in mind that they may be incomplete, erroneous, or not sorted by time.
Use them to refine your answer, but do not contradict the explicit history of recent messages.
"""

global_summary_marker = "\nGlobal dialogue summary (overall picture, key decisions and facts from the entire conversation):\n"

recent_summary_marker = "\nSummary of the recent topic (brief summary of the recent part of the dialogue not yet included in the global summary):\n"

error_in_provider = 'An error occurred while accessing the model provider. Infinite retry attempts are being made with a 60-second interval. You can stop the program if a successful request message does not appear for a long time'

success_in_provider = 'The error has been resolved, continuing work'

empty_reply_context_hint = (
    'The model has returned empty answers several times in a row. '
    'Its context window may be too small for the current prompt — try increasing the model context limit (num_ctx / token_limit) and retry.'
)

wrong_command = 'Wrong or missing command'

warn_command_text_1 = "Protocol violation detected:"

warn_command_text_2 = "Only one command (one call) per message is allowed. Do not write multiple commands (different or the same) in one message."

warn_command_text_3 = "Command must start at the beginning of the message."

warn_command_text_4 = "Command is inside a Markdown block. Call commands outside formatting."

warn_command_text_5 = "Command is inside a JSON structure. Use pure !!!command!!! format."

warn_command_text_6 = "Command is inside markdown formatting (bold, italic, code, etc.)."

warn_command_text_7 = (
    'Do not use !!!skip!!! automatically. '
    'If the command is invalid, fix it; if you intended a normal message, send it without any command marker. '
    'Use !!!skip!!! only when the system mistakenly interprets a normal message as a command.'
)

warn_command_text_8 = 'Available tools:'

no_markdown_instruction = 'IMPORTANT: Do not use Markdown (e.g., **bold**, *italic*, `code`, lists with * or -). Write in plain text. Markdown is allowed only if explicitly required for formatted code or data, but in regular conversation avoid it.'

yes_no_instruction = """
You must answer only "Yes." or "No." Do not add any additional text, explanations, or punctuation other than a single period at the end. This is critically important for the system to parse your response correctly.
Examples of correct answers:
- Yes.
- No.
Examples of incorrect answers:
- Yes, I think so.
- No, because...
- Probably yes.
- Yep.
- Definitely not.
Always answer exactly "Yes." or "No." depending on your decision.
"""

yes_word = "Yes."

no_word = "No."

cut_message_prompt = '''You are an AI message compressor. The user will send you their message.
Your task is to reply with that same message on behalf of the user, paraphrasing to shorten it, without giving any comments. Just remove the fluff.
If several words can be replaced by one, do so. No detail should be lost.
Do not shorten ```highlighted text```, !!!commands!!!, quotes, links, formulas, code, or other elements that must not be shortened.
If there is nothing to shorten, simply rewrite the message unchanged.
The user's message will be replaced by your message and embedded into the conversation, which is why you cannot give comments, lead-ins, or any extraneous text.'''

write_shortly_prompt = '\nTry to write concisely to save context.'

# Single hint for old-GIGO roles (replaces write_shortly + separate English "10 sentences")
gigo_role_short_hint = '\nRespond in at most about 10 short sentences. Be concise.\n'

prompt_chunk_summary = "Concisely summarize the essence of the given dialogue fragment. Highlight key facts, decisions, and important details. Response — 1-2 sentences."

prompt_global_summary = "Based on the summaries of individual fragments, create a single global summary of the entire dialogue. Describe the main topics, decisions made, and key facts. Use 2-4 sentences."

prompt_recent_summary = "Based on the summaries of fragments, create a brief summary of the recent conversation topic. Highlight the essence of the discussion and important details. Use 1-3 sentences."

text_tokens_coefficient = 0.5 # average coefficient for English

gigo_intention_prompt = '''Analyze the user's task and answer the following questions (each on a new line):
1. What does the user mean?
2. What does the user want to achieve?
3. How will the user know that everything worked out?
4. What must the user not lose?
5. What opportunities do the available tools provide? What are the limitations for the executors?

Answer strictly in the format:
1. ...
2. ...
3. ...
4. ...
5. ...
'''

gigo_entropy_instruction = "Use this line as an external source of entropy when choosing directions for finding ideas. The idea should not deviate from the client's task, do not invent something that is not in the task, the idea should not exceed the task. Don't quote, analyze, or mention her in the reply. By its very existence, it will allow you to generate a random idea:"

#gigo_role_generation_prompt = 'Come up with an unusual but appropriate role for an expert who will generate an idea for the task. The role should be from an area as far as possible from the topic of the task to ensure a fresh perspective. Respond with only the role name.'
gigo_role_generation_prompt = 'Come up with a role for an expert who will generate an idea for the task. Respond with only the role name.'

gigo_idea_generation_prompt_1 = 'You are a '
gigo_idea_generation_prompt_2 = '. Using the task, user intention, available information, and concept (if any), generate one bold but feasible idea for solving the task. Respond briefly, 3-5 sentences.'

gigo_filter_ideas_prompt = 'Evaluate the following ideas on a scale from 1 to 10 (where 10 is the best) according to the criteria: novelty, feasibility, relevance to the task. Return only the numbers of ideas that scored >= 7, separated by commas without spaces (e.g., 1,3,5). Do not write anything other than the numbers.'

gigo_dreamer_prompt = 'You are a dreamer. Develop this idea into the most ambitious, ideal solution, ignoring limitations. Describe what it could look like in the best of worlds.'

gigo_realist_prompt = 'You are a realist. Develop this idea into a practical, feasible solution, describing specific steps and realistic resources.'

gigo_critic_prompt = 'You are a critic. Identify weaknesses, risks, and potential problems of this idea. Suggest how to mitigate them.'

gigo_synthesize_prompt = 'Combine three perspectives (dreamer, realist, critic) on the original idea into one balanced developed version. Consider ambition, feasibility, and risk mitigation. Respond in 5-7 sentences.'

gigo_choose_best_prompt = 'From the following developed ideas, choose the one that best matches the task and user intention. Return only the idea number (digit). Do not write anything other than the number.'

gigo_build_answer_prompt_1 = 'Based on the chosen idea, compose a final response for the user. Include:\n- The task (rephrase briefly)\n- The concept (if any)\n- A detailed action plan ('
gigo_build_answer_prompt_2 = ' points)\n\nUse plain text, no markdown.'

gigo_label_task = 'Task:\n'
gigo_label_intention = 'Intention:\n'
gigo_label_additional_info = 'Additional information:\n'
gigo_label_concept = 'Concept:\n'
gigo_label_idea = 'Idea '
gigo_label_colon = ': '
gigo_label_original_idea = 'Original idea:\n'
gigo_label_best_idea = 'Best idea:\n'
gigo_label_answer = 'Answer:\n'
gigo_revise_prompt = 'Rewrite the following answer, improving its completeness, clarity, and relevance to the task. Preserve the structure (task, concept, plan). Respond only with the corrected version.\n\n'

situational_assessment_instructions = '''Generate every message in the following format:
1. Answer the preparatory questions, one sentence per answer, each on a new line:
a) Who sent the last message, at what stage of the dialogue am I, and what happened immediately before this generation?
b) At what stage is the task (and the plan, if provided)? What files and other working materials are available, in what state, and how are they related to the task?
c) Additional context. What else must be taken into account when forming the next action or answer?
d) What must be done to achieve the result? Are there enough details and capabilities, or is it necessary to get information, involve the executor, or clarify the task?
e) What specific next step should be taken and what should the next generation produce: a reply to the user, a tool call, a message to the executor, or completion?
f) What details, arguments, and results must go into the next output so that it advances the task?
g) What result do I expect from the tool or the interlocutor I am addressing? What will let me continue the task?
2. Write the marker --FINAL-- on a new line; the system cuts the answers at it — they are only needed to help create the final text.
3. Write the final text, which is a tool call or a message to Ivan.
Never invent information about system state, available tools, or other agents.'''

ivan_situational_instructions = '''Generate every message in the following format:
1. Answer the preparatory questions, one sentence per answer, each on a new line:
a) Who sent the last message, at what stage of the work am I, and what happened immediately before this generation?
b) At what stage is the subtask (and the plan, if provided)? What files and other working materials are available, in what state, and how are they related to the subtask?
c) Additional context. What else must be taken into account when forming the next action or answer?
d) What must be done to achieve the result? Are there enough details and capabilities, or is it necessary to get information, call a tool, or contact Milana?
e) What specific next step should be taken and what should the next generation produce: a tool call, a message to Milana, or completion?
f) What details, arguments, and results must go into the next output so that it advances the subtask?
g) What result do I expect from the tool or from Milana? What will let me continue the subtask?
2. Write the marker --FINAL-- on a new line; the system cuts the answers at it — they are only needed to help create the final text.
3. Write the final text, which is a tool call or a message to Milana.
Never invent information about system state, available tools, or other agents.'''

final_marker = 'FINAL'

class SystemTextContainer:
    def __init__(self):
        self.summarize_prompt = summarize_prompt
        self.found_info_1 = found_info_1
        self.grouping_prompt_1 = grouping_prompt_1
        self.grouping_prompt_2 = grouping_prompt_2
        self.system_role_text = system_role_text
        self.operator_role_text = operator_role_text
        self.worker_role_text = worker_role_text
        self.func_role_text = func_role_text
        self.client_message_label = client_message_label
        self.client_role_text = client_role_text
        self.client_messages_operator_note = client_messages_operator_note
        self.client_interrupt_mode_note = client_interrupt_mode_note
        self.start_dialog_history = start_dialog_history
        self.make_exec_first = make_exec_first
        self.gigo_dreamer = gigo_dreamer
        self.gigo_realist = gigo_realist
        self.gigo_critic = gigo_critic
        self.gigo_questions = gigo_questions
        self.gigo_found_info = gigo_found_info
        self.gigo_dreamer_note = gigo_dreamer_note
        self.gigo_realist_note = gigo_realist_note
        self.gigo_critic_note = gigo_critic_note
        self.gigo_role_answer_1 = gigo_role_answer_1
        self.gigo_role_answer_2 = gigo_role_answer_2
        self.gigo_make_plan_1 = gigo_make_plan_1
        self.gigo_make_plan_num = gigo_make_plan_num
        self.gigo_make_plan_2 = gigo_make_plan_2
        self.gigo_return_1 = gigo_return_1
        self.gigo_return_2 = gigo_return_2
        self.gigo_next_role = gigo_next_role
        self.gigo_final_role = gigo_final_role
        self.gigo_final_role_2 = gigo_final_role_2
        self.start_load_attachments_text = start_load_attachments_text
        self.end_load_attachments_text = end_load_attachments_text
        self.marker_decision_approve = marker_decision_approve
        self.marker_decision_revise = marker_decision_revise
        self.marker_decision_unsure = marker_decision_unsure
        self.marker_new_task = marker_new_task
        self.prompt_decomposition_1 = prompt_decomposition_1
        self.prompt_decomposition_2 = prompt_decomposition_2
        self.prompt_evaluation_1 = prompt_evaluation_1
        self.prompt_evaluation_2 = prompt_evaluation_2
        self.prompt_evaluation_3 = prompt_evaluation_3
        self.prompt_evaluation_4 = prompt_evaluation_4
        self.prompt_evaluation_5 = prompt_evaluation_5
        self.prompt_decision_1 = prompt_decision_1
        self.prompt_decision_2 = prompt_decision_2
        self.prompt_decision_3 = prompt_decision_3
        self.prompt_decision_4 = prompt_decision_4
        self.prompt_decision_5 = prompt_decision_5
        self.prompt_critic_principles = prompt_critic_principles
        self.prompt_librarian_questions_1 = prompt_librarian_questions_1
        self.prompt_librarian_questions_2 = prompt_librarian_questions_2
        self.prompt_librarian_questions_3 = prompt_librarian_questions_3
        self.prompt_librarian_questions_4 = prompt_librarian_questions_4
        self.prompt_decision_librarian_context = prompt_decision_librarian_context
        self.summarize_text_some_phrases = summarize_text_some_phrases
        self.annotation_available_prompt = annotation_available_prompt
        self.err_image_process_text_infoloaders = err_image_process_text_infoloaders
        self.text_on_image_prompt_infoloaders = text_on_image_prompt_infoloaders
        self.err_image_process_pdf_infoloaders = err_image_process_pdf_infoloaders
        self.page_pdf_prompt_infoloaders = page_pdf_prompt_infoloaders
        self.attachment_prompt_infoloaders = attachment_prompt_infoloaders
        self.unprocessable_file_infoloaders = unprocessable_file_infoloaders
        self.file_processing_error_infoloaders = file_processing_error_infoloaders
        self.image_processing_error_infoloaders = image_processing_error_infoloaders
        self.corrupted_zip_infoloaders = corrupted_zip_infoloaders
        self.zip_processing_error_infoloaders = zip_processing_error_infoloaders
        self.unsupported_format_infoloaders = unsupported_format_infoloaders
        self.file_open_error_infoloaders = file_open_error_infoloaders
        self.zip_archive_name_infoloaders = zip_archive_name_infoloaders
        self.model_early_loading_error_text = model_early_loading_error_text
        self.excel_cheet_text = excel_cheet_text
        self.excel_cheet_size_text = excel_cheet_size_text
        self.excel_cheet_strings_text = excel_cheet_strings_text
        self.excel_cheet_columns_text = excel_cheet_columns_text
        self.excel_cheet_data_text = excel_cheet_data_text
        self.excel_cheet_error_text = excel_cheet_error_text
        self.excel_empty_text = excel_empty_text
        self.excel_error_text = excel_error_text
        self.annotation_failed_text = annotation_failed_text
        self.user_review_text2 = user_review_text2
        self.user_review_text3 = user_review_text3
        self.user_review_text4 = user_review_text4
        self.what_is_func_text = what_is_func_text
        self.what_is_func_text_not_at_start = what_is_func_text_not_at_start
        self.only_one_func_text = only_one_func_text
        self.last_messages_marker = last_messages_marker
        self.rag_context_marker = rag_context_marker
        self.global_summary_marker = global_summary_marker
        self.recent_summary_marker = recent_summary_marker
        self.error_in_provider = error_in_provider
        self.success_in_provider = success_in_provider
        self.empty_reply_context_hint = empty_reply_context_hint
        self.wrong_command = wrong_command
        self.warn_command_text_1 = warn_command_text_1
        self.warn_command_text_2 = warn_command_text_2
        self.warn_command_text_3 = warn_command_text_3
        self.warn_command_text_4 = warn_command_text_4
        self.warn_command_text_5 = warn_command_text_5
        self.warn_command_text_6 = warn_command_text_6
        self.warn_command_text_7 = warn_command_text_7
        self.warn_command_text_8 = warn_command_text_8
        self.no_markdown_instruction = no_markdown_instruction
        self.yes_no_instruction = yes_no_instruction
        self.yes_word = yes_word
        self.no_word = no_word
        self.cut_message_prompt = cut_message_prompt
        self.write_shortly_prompt = write_shortly_prompt
        self.gigo_role_short_hint = gigo_role_short_hint
        self.prompt_chunk_summary = prompt_chunk_summary
        self.prompt_global_summary = prompt_global_summary
        self.prompt_recent_summary = prompt_recent_summary
        self.text_tokens_coefficient = text_tokens_coefficient
        self.gigo_intention_prompt = gigo_intention_prompt
        self.gigo_entropy_instruction = gigo_entropy_instruction
        self.gigo_role_generation_prompt = gigo_role_generation_prompt
        self.gigo_idea_generation_prompt_1 = gigo_idea_generation_prompt_1
        self.gigo_idea_generation_prompt_2 = gigo_idea_generation_prompt_2
        self.gigo_filter_ideas_prompt = gigo_filter_ideas_prompt
        self.gigo_dreamer_prompt = gigo_dreamer_prompt
        self.gigo_realist_prompt = gigo_realist_prompt
        self.gigo_critic_prompt = gigo_critic_prompt
        self.gigo_synthesize_prompt = gigo_synthesize_prompt
        self.gigo_choose_best_prompt = gigo_choose_best_prompt
        self.gigo_build_answer_prompt_1 = gigo_build_answer_prompt_1
        self.gigo_build_answer_prompt_2 = gigo_build_answer_prompt_2
        self.gigo_label_task = gigo_label_task
        self.gigo_label_intention = gigo_label_intention
        self.gigo_label_additional_info = gigo_label_additional_info
        self.gigo_label_concept = gigo_label_concept
        self.gigo_label_idea = gigo_label_idea
        self.gigo_label_colon = gigo_label_colon
        self.gigo_label_original_idea = gigo_label_original_idea
        self.gigo_label_best_idea = gigo_label_best_idea
        self.gigo_label_answer = gigo_label_answer
        self.gigo_revise_prompt = gigo_revise_prompt
        self.situational_assessment_instructions = situational_assessment_instructions
        self.ivan_situational_instructions = ivan_situational_instructions
        self.final_marker = final_marker

def system_text_container():
    return SystemTextContainer()