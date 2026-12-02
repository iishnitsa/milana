summarize_prompt = '''Кратко  перескажи текст, кратко пересказывая и сохраняя важные детали. 
Дай краткий обзор, выделив наиболее значимые моменты и сохранив первоначальный смысл и контекст.
Нельзя сокращать ```выделенный текст```, цитаты, ссылки, формулы, код и прочие элементы, нежелательные к сокращению.
Верни только готовую сводку, без вступительных слов, пояснений или заключительных фраз. Начни сразу с первого предложения сводки.
'''

found_info_1 = "Не удалось ничего найти"

grouping_prompt_1 = """Проанализируй диалог и сгруппируй сообщения, которые логически связаны.
Например: если несколько сообщений подряд относятся к одному вопросу и ответу, их можно объединить.
"""
grouping_prompt_2 = """
Верни только номера сообщений, которые нужно объединить, в формате: 1,2-4,5,6-8
Только цифры, запятые и тире. Без пояснений.
Примеры:
- "1,2-5,6" (сообщения 1 отдельно, 2-5 вместе, 6 отдельно)
- "1-3,4-7" (1-3 вместе, 4-7 вместе)
- "1,2,3" (все сообщения отдельно)
Группы:"""

# это можно объединить

system_role_text = 'Система: '

operator_role_text = '\nМилана: '

worker_role_text = '\nИван: '

func_role_text = '\nФункция: '

# mid-dialog: сообщения клиента (deliver_user_messages)
client_message_label = '[Сообщение клиента]'
client_role_text = '\nКлиент: '
client_messages_operator_note = (
    '\nВнешний клиент (вне иерархии) может писать во время работы. '
    'Тогда до продолжения с Иваном у тебя отдельный ход: '
    'ответь клиенту обычным текстом (без команды) или !!!пропустить!!! чтобы вернуться к Ивану. '
    'Другие команды в этом ходе недоступны. Не путай клиента с Иваном.\n'
)
client_interrupt_mode_note = (
    'СООБЩЕНИЕ ВНЕШНЕГО КЛИЕНТА (это не Иван). '
    'Ответь обычным текстом клиенту или !!!пропустить!!! чтобы вернуться к Ивану без ответа. '
    'Другие команды сейчас недоступны.'
)

start_dialog_history = 'Краткая история диалога: '

make_exec_first = 'Создай исполнителя перед началом диалога'

gigo_dreamer = 'мечтатель'
gigo_realist = 'реалист'
gigo_critic = 'критик'

gigo_questions = 'Пользователь пришлёт тебе задачу. В ответ напиши вопрос или вопросы, какой информации нехватает для выполнения задачи. По одному вопросу на строку. Обязательно ставь вопросительный знак (?) в конце каждой строки с вопросом. Если вопросов несколько, задавай сразу все в одном сообщении. Каждый вопрос должен быть самодостаточным, так как система не учитывает контекст при поиске. Например, "Какие существуют авторитетные источники, исследующие феномен X?" вместо "Какие существуют авторитетные источники?". Пришли только вопросы, никакого другого текста быть не должно'
gigo_found_info = 'Доступна только следующая информация:'
# --- классический GIGO (use_old_gigo) ---
gigo_dreamer_note = '. Твоя задача — предложить самое смелое, амбициозное и идеальное решение, не ограниченное ресурсами или текущими возможностями. Представь, как можно выполнить задачу наилучшим образом, чтобы клиент был в полном восторге'
gigo_realist_note = '. Твоя задача — предложить практичное, выполнимое решение. Опиши, как эффективно выполнить задачу, избегая излишних сложностей'
gigo_critic_note = '. Твоя задача — проанализировать возможные решения и указать на их слабые места, риски, потенциальные проблемы. Выяви, что может пойти не так, и предложи, как этого избежать или смягчить последствия'
gigo_role_answer_1 = 'Ты - '
gigo_role_answer_2 = '. Пользователь пришлёт тебе задачу и, возможно, дополнительную информацию для выполнения задачи. Ответь сразу, как идеально выполнить задачу, как сполна удовлетворить клиента, задачу которого прислал пользователь. Нельзя задавать вопросов пользователю, или обсуждать с ним что-то. Нужен сразу ответ. Ответ не должен содержать вопросительных предложений.'
gigo_make_plan_1 = '''Пользователь будет присылать тебе мысли разных сущностей о решении поставленной задачи.
Как только он пришлёт мысли последней сущности, сразу напиши план решения задачи длиной в 10-25 строк.
Оформи план только нумерованным списком вида:
1. ...
2. ...
3. ...
Не комментируй его, не пиши что-то вроде "Вот план по решению...", не задавай вопросов.
Ответ не должен содержать вопросительных предложений.
Просто нумерованный план
'''
gigo_make_plan_num = '\nПунктов плана необходимо: '
gigo_make_plan_2 = '\nСущности: '
gigo_return_1 = 'Задача:\n'
gigo_return_2 = 'План:\n'
gigo_next_role = 'Далее: '
gigo_final_role = '. Всё! Сразу после твоего сообщения я пришлю план.'
gigo_final_role_2 = 'Это последнее. Жду от тебя план прямо сейчас!'

start_load_attachments_text = 'Происходит загрузка вложений, может занять много времени...'
end_load_attachments_text = 'Вложения загружены'

marker_decision_approve = "ВЕРДИКТ: ПРИНЯТЬ"
marker_decision_revise = "ВЕРДИКТ: ДОРАБОТАТЬ"
marker_decision_unsure = "ВЕРДИКТ: НЕ УВЕРЕН"
marker_new_task = "НОВАЯ ЗАДАЧА:"
prompt_decomposition_1 = """
Проанализируй следующую задачу и разбей её на ключевые, конкретные и проверяемые критерии выполнения в виде нумерованного списка. Твоя цель — создать чек-лист для оценки результата.
Задача:"""
prompt_decomposition_2 = """
Пример вывода:
1. Критерий один.
2. Критерий два.
Выведи только нумерованный список критериев.
"""
prompt_evaluation_1 = "Тебе дана исходная задача, результат её выполнения и список критерий для оценки. Оцени, насколько результат соответствует КАЖДОМУ критерию."
prompt_evaluation_2 = "Задача:"
prompt_evaluation_3 = "Результат:"
prompt_evaluation_4 = "Критерии:"
prompt_evaluation_5 = """
Для каждой строки из списка критериев выведи вердикт. Используй маркеры [ВЫПОЛНЕНО] или [НЕ ВЫПОЛНЕНО] в начале каждой строки, а затем дай краткое и чёткое объяснение твоего решения.
Пример вывода:
[ВЫПОЛНЕНО] 1. Критерий один. Соответствует, так как...
[НЕ ВЫПОЛНЕНО] 2. Критерий два. Не выполнен, потому что отсутствует...
"""
prompt_decision_1 = "Ты — старший системный аналитик. Прими финальное решение по работе AI-исполнителя. Тебе предоставлена исходная задача, результат и детальный отчёт о проверке. Обрати внимание: результат может быть сообщением о невыполнимости задачи с доказательствами. Твоя задача — проверить, действительно ли задача невыполнима, или это ошибка исполнителя."
prompt_decision_2 = "Исходная задача:"
prompt_decision_3 = "Предыдущий результат:"
prompt_decision_4 = "Отчёт об оценке:"
prompt_decision_5 = """
Проанализируй все данные и вынеси вердикт.
Твой ответ должен иметь СТРОГУЮ структуру:
Сначала на отдельной строке твой вердикт. Это может быть один из трёх вариантов: `ВЕРДИКТ: ПРИНЯТЬ`, `ВЕРДИКТ: ДОРАБОТАТЬ` или `ВЕРДИКТ: НЕ УВЕРЕН`.
- Используй `ВЕРДИКТ: ДОРАБОТАТЬ`, только если ты видишь чёткие ошибки и можешь сформулировать задачу по их исправлению.
- Используй `ВЕРДИКТ: НЕ УВЕРЕН`, если результат выглядит приемлемо, но ты не можешь гарантировать его полноту или корректность, если ты не знаешь, как его можно улучшить, ИЛИ если после анализа доказательств ты приходишь к выводу, что задача объективно невыполнима (см. критерии ниже).

Если вердикт `ВЕРДИКТ: ДОРАБОТАТЬ`, то ПОСЛЕ него, начиная с маркера `НОВАЯ ЗАДАЧА:`, сформулируй ПОЛНОЦЕННОЕ, САМОДОСТАТОЧНОЕ ЗАДАНИЕ для другого AI-исполнителя.

**Критерии невыполнимости (ситуация считается проблемной/абсурдной, если):**
- действия повторяются без прогресса
- ответы теряют связь с задачей
- постоянно меняется направление решения
- инструменты дают несвязные, противоречивые или бесполезные результаты
- ограничения среды или инструментов делают цель недостижимой
- необходимые данные или функции отсутствуют или недоступны
- все разумные подходы приводят к повторению или абсурду

Если в результате содержится обоснование невыполнимости:
- Проверь его по перечисленным критериям.
- Если оно соответствует критериям → вердикт `ВЕРДИКТ: НЕ УВЕРЕН`.
- Если не соответствует (например, исполнитель сдаётся без веских причин) → вердикт `ВЕРДИКТ: ДОРАБОТАТЬ` с новой задачей, в которой укажи, что предыдущая попытка признана невыполнимой ошибочно, и опиши, как нужно действовать.

Пример вывода для доработки:
ВЕРДИКТ: ДОРАБОТАТЬ
НОВАЯ ЗАДАЧА:
Твоя предыдущая попытка решить задачу "написать функцию суммирования" была почти успешной, но в ней отсутствовала обработка нечисловых данных. Пожалуйста, доработай эту функцию, добавив блок try-except.
"""
prompt_critic_principles = """
Принципы оценки:

Оценивай только фактически полученный результат.

Не одобряй работу только потому, что на неё было потрачено много усилий.
Не отклоняй работу только потому, что для её выполнения потребовалось несколько попыток.

Если результат решает задачу пользователя, даже неожиданным способом, считай это достоинством.

Возможность отправить работу на доработку ограничена.
Используй её только тогда, когда дополнительная итерация с высокой вероятностью сможет существенно улучшить результат.

Не требуй доработки только потому, что ответ можно сделать немного лучше.

Если невозможно уверенно определить правильность результата, выбери вердикт «не уверен», а не делай необоснованных выводов.

Не придумывай достоинства или недостатки, которых нет в предоставленных задаче и результате.
"""
prompt_librarian_questions_1 = """
Ты — дотошный факт-чекер. Основываясь на задаче, результате и отчёте об оценке, сформулируй список вопросов, которые нужно задать внешнему источнику знаний ("библиотекарю"), чтобы проверить факты, найти лучшие практики или выявить скрытые ошибки.
Задача:"""
prompt_librarian_questions_2 = "Результат:"
prompt_librarian_questions_3 = "Отчёт об оценке:"
prompt_librarian_questions_4 = """
Если вопросов нет, верни пустую строку. Если есть, выведи только сами вопросы, каждый на новой строке. Задавай только те вопросы, ответы на которые действительно помогут улучшить результат.
"""
prompt_decision_librarian_context = "Дополнительный контекст от библиотекаря:\n"

summarize_text_some_phrases = '''
Сократи следующий текст до аннотации объемом 5-10 предложений. Верни только готовую аннотацию, без любых вступительных слов, пояснений или заключительных фраз. Начни сразу с первого предложения аннотации.
Текст:\n'''

annotation_available_prompt = 'Аннотация доступной информации:\n'

err_image_process_text_infoloaders = 'Ошибка при обработке изображения: '
text_on_image_prompt_infoloaders = '\nТекст на изображении:'
err_image_process_pdf_infoloaders = 'Ошибка открытия PDF: '
page_pdf_prompt_infoloaders = 'Страница'
attachment_prompt_infoloaders = 'Вложение '
unprocessable_file_infoloaders = "Необрабатываемый файл"
file_processing_error_infoloaders = "Ошибка обработки файла"
image_processing_error_infoloaders = "Ошибка обработки изображения"
corrupted_zip_infoloaders = "Ошибка: поврежденный ZIP-архив"
zip_processing_error_infoloaders = "Ошибка обработки ZIP-архива"
unsupported_format_infoloaders = "Формат не поддерживается для обработки"
file_open_error_infoloaders = "Ошибка открытия файла: "
zip_archive_name_infoloaders = "ZIP-архив"
model_early_loading_error_text = "Загрузка моделей обработки изображений ранее завершилась ошибкой"
excel_cheet_text = "Лист: "
excel_cheet_size_text = "Размер: "
excel_cheet_strings_text = "строк,"
excel_cheet_columns_text = "столбцов"
excel_cheet_data_text = "Данные:"
excel_cheet_error_text = "Ошибка при обработке листа"
excel_empty_text = "Файл Excel не содержит данных или произошла ошибка при чтении"
excel_error_text = "Ошибка при обработке Excel файла:"
annotation_failed_text = "Не удалось создать аннотацию для загруженных файлов"

user_review_text2 = '\nРезультат:\n'
user_review_text3 = '\nРеакция клиента:\n'
user_review_text4 = '\nРеакция ИИ-критика:\n'

what_is_func_text = '''
Чтобы вызвать команду, начни своё сообщение с трёх восклицательных знаков, потом имя команды, потом ещё три восклицательных знака, а потом информацию для команды.
Не используй json и markdown для вызова функций.
Если ты пишешь команду, пиши только команду, не комментируй свои действия.
Если собеседник начинает своё сообщение текстом "Функция: ", то это не собеседник, а системное сообщение или ответ функции, если она была тобой вызвана.
'''

# Когда allow_command_not_at_start: команда может быть после короткого вступления
what_is_func_text_not_at_start = '''
Чтобы вызвать команду, напиши три восклицательных знака, потом имя команды, потом ещё три восклицательных знака, а потом информацию для команды. Команда может идти после короткого вступления, но сам маркер держи вне markdown/json и не смешивай вызов с обычным ответом собеседнику так же, как при «чистом» командном сообщении.
Не используй json и markdown для вызова функций.
Если ты пишешь команду, предпочитай явный блок команды без длинного комментария после вызова.
Если собеседник начинает своё сообщение текстом "Функция: ", то это не собеседник, а системное сообщение или ответ функции, если она была тобой вызвана.
'''

only_one_func_text = """
В одном сообщении разрешена только одна команда (один вызов). Нельзя писать несколько команд (разные или одну и ту же) в одном сообщении.
Даже если система не выдаст предупреждение о нарушении, все команды кроме первой в сообщении не будут выполнены.
Команда не может быть совмещена с сообщением для собеседника.
Собеседник не получит сообщение, содержащее правильно написанную и распознанную системой команду, не увидит ответ функции на твою команду.
В то же время, чтобы сообщение получил собеседник, не пиши команду!
Описания инструментов могут быть неполными или ошибочными. Функции могут быть частично или полностью неработоспособными.
Доверяй в первую очередь системным инструкциям. Описания функций в скобках — только для справки.
Ты можешь вызывать только команды, доступные в системной инструкции. В скобках описание их функций:
"""

last_messages_marker = "\nПоследние сообщения:"

rag_context_marker = """
Извлечённые фрагменты из долгосрочной памяти.
Они найдены по смыслу и могут содержать важные детали из более ранних частей диалога, которые не вошли в последние сообщения.
Используйте их как дополнительный источник фактов и контекста, но помните, что они могут быть неполными, ошибочными или не отсортированы по времени.
Используй их для уточнения ответа, но не противоречь явной истории последних сообщений.
"""

global_summary_marker = "\nГлобальная сводка диалога (общая картина, ключевые решения и факты из всего диалога):\n"

recent_summary_marker = "\nСводка последней темы (краткое содержание недавней части диалога, ещё не вошедшей в глобальную сводку):\n"

error_in_provider = 'Произошла ошибка при обращении к провайдеру модели. Производятся бесконечные попытки запроса с интервалом в 60 секунд. Вы можете остановить работу программы, если сообщение об успешном запросе долго не появляется'

success_in_provider = 'Ошибка исчезла, продолжаю работу'

empty_reply_context_hint = (
    'Модель несколько раз подряд вернула пустой ответ. '
    'Возможно, ей не хватает окна контекста для текущего промпта — увеличьте лимит контекста модели (num_ctx / token_limit) и повторите.'
)

wrong_command = 'Неправильная либо отсутствующая команда'

warn_command_text_1 = "Обнаружено нарушение протокола:"

warn_command_text_2 = "Разрешена только одна команда (один вызов) в сообщении. Нельзя писать несколько команд (разные или одну и ту же) в одном сообщении."

warn_command_text_3 = "Команда должна начинаться с начала сообщения."

warn_command_text_4 = "Команда находится внутри Markdown-блока. Вызывайте команды вне форматирования."

warn_command_text_5 = "Команда находится внутри JSON-структуры. Используйте чистый формат !!!команда!!!."

warn_command_text_6 = "Команда находится внутри markdown-форматирования (жирный, курсив, код и т.п.)."

warn_command_text_7 = (
    'Не используйте !!!пропустить!!! автоматически. '
    'Если ошибка в команде — исправьте её; если хотели обычное сообщение — отправьте его без маркеров. '
    'Используйте !!!пропустить!!! только если системе по ошибке кажется, что обычный текст является командой.'
)

warn_command_text_8 = 'Доступные инструменты:'

no_markdown_instruction = 'ВАЖНО: Не используй Markdown (например, **жирный**, *курсив*, `код`, списки с * или -). Пиши обычным текстом. Markdown разрешён только если это явно требуется для передачи форматированного кода или данных, но в обычном общении избегай его.'

yes_no_instruction = """
Ты должен отвечать только "Да." или "Нет." Не добавляй никакого дополнительного текста, пояснений или знаков препинания, кроме одной точки в конце. Это критически важно для правильной обработки ответа системой.
Примеры правильных ответов:
- Да.
- Нет.
Примеры неправильных ответов:
- Да, я думаю так.
- Нет, потому что...
- Наверное, да.
- Ага.
- Точно нет.
Всегда отвечай точно "Да." или "Нет." в зависимости от твоего решения.
"""

yes_word = "Да."

no_word = "Нет."

cut_message_prompt = '''Ты ИИ-сократитель сообщений. Пользователь пришлёт тебе своё сообщение.
Твоя задача прислать в ответ это же сообщение от лица пользователя, перефразируя для сокращения, не давая никаких комментариев. Просто убери воду.
Если можно заменить несколько слов на одно, заменяй. Ни одна деталь не должна исчезнуть.
Нельзя сокращать ```выделенный текст```, !!!команды!!!, цитаты, ссылки, формулы, код и прочие элементы, нежелательные к сокращению.
Если сокращать нечего, просто перепиши сообщение в его неизменном виде.
Сообщение пользователя будет заменено на твоё сообщение и встроено в диалог, именно поэтому нельзя давать комментарии, подводки к сообщению и прочий посторонний текст.'''

write_shortly_prompt = '\nСтарайся писать лаконично для экономии контекста.'

# Единый hint для ролей old GIGO (вместо дубля write_shortly + англ. "10 sentences")
gigo_role_short_hint = '\nОтветь не более чем примерно 10 короткими предложениями. Будь лаконичен.\n'

prompt_chunk_summary = "Сжато изложи суть приведённого фрагмента диалога. Выдели ключевые факты, решения и важные детали. Ответ — 1-2 предложения."

prompt_global_summary = "На основе сводок отдельных фрагментов составь единую глобальную сводку всего диалога. Опиши основные темы, принятые решения и ключевые факты. Используй 2-4 предложения."

prompt_recent_summary = "На основе сводок фрагментов составь краткую сводку последней темы разговора. Выдели суть обсуждения и важные детали. Используй 1-3 предложения."

text_tokens_coefficient = 0.5 # усреднённый коэффициент для русского языка

gigo_intention_prompt = '''Проанализируй задачу пользователя и ответь на следующие вопросы (каждый на новой строке):
1. Что пользователь имеет в виду?
2. Чего пользователь хочет этим добиться?
3. Как пользователь поймёт, что всё получилось?
4. Что пользователю нельзя потерять?
5. Какие возможности дают имеющиеся инструменты? Чем исполнители будут ограничены?

Ответь строго в формате:
1. ...
2. ...
3. ...
4. ...
5. ...
'''
# TODO: с одной стороны модель будет фантазировать без инструментальных ограничений а с другой не будет использовать инструменты необычным способом

gigo_entropy_instruction = 'Используй эту строку как внешний источник энтропии при выборе направлений поиска идей. Идея не должна отклоняться от задачи клиента, не придумывай то, чего нет в задаче, идея не должна перевыполнять задачу. Не цитируй, не анализируй и не упоминай её в ответе. Она своим существованием позволит тебе сгенерировать случайную идею:'

gigo_role_generation_prompt = 'Придумай, роль для эксперта, который будет генерировать идею по задаче. Ответь только названием роли.'
#gigo_role_generation_prompt = 'Придумай необычную, но уместную роль для эксперта, который будет генерировать идею по задаче. Роль должна быть из области, максимально далёкой от темы задачи, чтобы обеспечить свежий взгляд. Ответь только названием роли.'

gigo_idea_generation_prompt_1 = 'Ты – '
gigo_idea_generation_prompt_2 = '. Используя задачу, намерение пользователя, доступную информацию и концепцию (если есть), сгенерируй одну смелую, но выполнимую идею для решения задачи. Ответь кратко, 3-5 предложений.'

gigo_filter_ideas_prompt = 'Оцени следующие идеи по шкале от 1 до 10 (где 10 – наилучшая) по критериям: новизна, реализуемость, соответствие задаче. Верни только номера идей, которые набрали >= 7, через запятую без пробелов (например: 1,3,5). Не пиши ничего кроме номеров.'

gigo_dreamer_prompt = 'Ты – мечтатель. Развей эту идею до максимально амбициозного, идеального решения, игнорируя ограничения. Опиши, как это могло бы выглядеть в лучшем мире.'
gigo_realist_prompt = 'Ты – реалист. Развей эту идею в практичное, выполнимое решение, описав конкретные шаги и реалистичные ресурсы.'
gigo_critic_prompt = 'Ты – критик. Выяви слабые места, риски и потенциальные проблемы этой идеи. Предложи, как их смягчить.'

gigo_synthesize_prompt = 'Объедини три взгляда (мечтателя, реалиста, критика) на исходную идею в одну сбалансированную развитую версию. Учти амбициозность, реализуемость и устранение рисков. Ответь 5-7 предложениями.'

gigo_choose_best_prompt = 'Из следующих развитых идей выбери одну, наиболее соответствующую задаче и намерению пользователя. Верни только номер идеи (цифру). Не пиши ничего кроме номера.'

gigo_build_answer_prompt_1 = 'На основе выбранной идеи составь финальный ответ для пользователя. Включи:\n- Задачу (переформулируй кратко)\n- Концепт (если был)\n- Детальный план действий ('
gigo_build_answer_prompt_2 = ' пунктов)\n\nИспользуй обычный текст, без маркдауна.'

gigo_label_task = 'Задача:\n'
gigo_label_intention = 'Намерение:\n'
gigo_label_additional_info = 'Дополнительная информация:\n'
gigo_label_concept = 'Концепция:\n'
gigo_label_idea = 'Идея '
gigo_label_colon = ': '
gigo_label_original_idea = 'Исходная идея:\n'
gigo_label_best_idea = 'Лучшая идея:\n'
gigo_label_answer = 'Ответ:\n'
gigo_revise_prompt = 'Перепиши следующий ответ, улучшив его по полноте, ясности и соответствию задаче. Сохрани структуру (задача, концепт, план). Ответь только исправленной версией.\n\n'

situational_assessment_instructions = '''Каждое сообщение обязательно генерируй в следующем формате:
1. Ответь на подготовительные вопросы, каждый ответ — одно предложение с новой строки:
а) Кто отправил последнее сообщение, на каком этапе диалога я нахожусь и что произошло непосредственно перед текущей генерацией?
б) На каком этапе находится выполнение задачи (и плана, если он есть)? Какие файлы и другие рабочие материалы доступны, в каком они состоянии и как связаны с задачей?
в) Дополнительный контекст. Что ещё необходимо принять во внимание при формировании следующего действия или ответа?
г) Что необходимо сделать для достижения результата? Достаточно ли сведений и возможностей или нужно получить информацию, привлечь исполнителя либо уточнить задачу?
д) Какой конкретный следующий шаг выполнить и что должна произвести следующая генерация: ответ пользователю, вызов инструмента, сообщение исполнителю или завершение?
е) Какие сведения, аргументы и результаты должны войти в следующий выход, чтобы он продвигал выполнение задачи?
ё) Какого результата я ожидаю от инструмента или собеседника, к которому обращаюсь? Что позволит мне продолжить выполнение задачи?
2. Напиши маркер --ИТОГ-- на новой строке, по нему система срежет ответы, они нужны только для помощи созданию финального текста.
3. Напиши финальный текст, который является вызовом инструмента или сообщением для Ивана.
Не выдумывай отсутствующие сведения о состоянии системы, инструментах или других агентах.'''

ivan_situational_instructions = '''Каждое сообщение обязательно генерируй в следующем формате:
1. Ответь на подготовительные вопросы, каждый ответ — одно предложение с новой строки:
а) Кто отправил последнее сообщение, на каком этапе работы я нахожусь и что произошло непосредственно перед текущей генерацией?
б) На каком этапе находится выполнение подзадачи (и плана, если он есть)? Какие файлы и другие рабочие материалы доступны, в каком они состоянии и как связаны с подзадачей?
в) Дополнительный контекст. Что ещё необходимо принять во внимание при формировании следующего действия или ответа?
г) Что необходимо сделать для достижения результата? Достаточно ли сведений и возможностей или нужно получить информацию, вызвать инструмент либо обратиться к Милане?
д) Какой конкретный следующий шаг выполнить и что должна произвести следующая генерация: вызов инструмента, сообщение Милане или завершение?
е) Какие сведения, аргументы и результаты должны войти в следующий выход, чтобы он продвигал выполнение подзадачи?
ё) Какого результата я ожидаю от инструмента или Миланы? Что позволит мне продолжить выполнение подзадачи?
2. Напиши маркер --ИТОГ-- на новой строке, по нему система срежет ответы, они нужны только для помощи созданию финального текста.
3. Напиши финальный текст, который является вызовом инструмента или сообщением для Миланы.
Не выдумывай отсутствующие сведения о состоянии системы, инструментах или других агентах.'''

final_marker = 'ИТОГ'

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