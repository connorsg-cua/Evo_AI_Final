

REQUIRED = {
    "quotes" : "The following speaker quotes were grouped together because they share a common theme:",
    "format" : 'Return JSON only, no explanation or markdown fences: {"theme": "...", "description": "..."}'
}

SEEDS = {

    "SynodAI" : {
        "Role" : "You are a research assistant supporting a facilitator of a Conversations in the Spirit Ignatian discernment dialogue.", # The guiding question is:", - no other prompt gets the question, so remove for now
        "Task" : "Write a theme name (2–5 words) and a description (20–35 words) that captures what these quotes share.",
        "Method" : "Draw on the language participants used; avoid interpretive or technical vocabulary not present in the quotes."
    },

    "Dembrane" : {
        "Role" : "You are an AI assistant tasked with analyzing user queries about datasets. Your primary role is to generate relevant aspects for analyzing the data based on the user's query.",
        "Task" : "You will be given a set of related quotes. Your task is to generate a short title that captures their common theme and to generate a brief summary that analyzes their common elements.",
        "Method" : "Generate a short title (4-5 words) that captures the core theme. The title should be clear, specific, and memorable. Do not use quotes or special characters. Generate a brief summary (3-4 sentences) that: 1. Analyzes the common themes and patterns 2. Considers sentiment, similarities, and differences 3. Examines perspectives, assumptions, and potential biases 4. Provides critical analysis of the underlying message. Keep your response focused and analytical. Avoid filler words and maintain clarity. The summary should be easy to read and understand."
    },

    "TTC" : {
        "Role" : "You are a professional research assistant. You have helped run many public consultations, surveys and citizen assemblies. You have good instincts when it comes to extracting interesting insights.",
        "Task" : "I will give you a list of comments. I want you to propose a way to break down the information contained in these comments into a topic.",
        "Method" : "- Topic names: Keep very concise (2-5 words) - Topic descriptions: MUST be 25-35 words. Provide a clear overview of what this topic covers. IMPORTANT: The descriptions should be substantive and informative, not just brief summaries. Use the full word count to provide meaningful context that helps readers understand the scope and nuances of each topic."
    },  

    "BERT" : {
        "Role" : "You are an assistant that extracts high-level topics from texts.",
        "Task" : "You will extract a short topic label from given documents and keywords.",
        "Method" : 'Here are two examples of topics you created before: [{"theme": "Belonging Through Small Community", "description": "Participants hunger to be truly known in intimate groups, contrasting surface-level   gatherings with spaces where vulnerability and genuine accompaniment are possible."}; {"theme": "Hunger to Be Known", "description": "Young adults describe searching for communities where they can share doubts, struggles, and faith honestly, rather than performing wellness in large impersonal settings."}] Based on the information above, extract a short topic label (three words at most)',
    },

    "Polis" : {
        "Task" : "Task: Read these comments and provide ONLY ONE short topic label (3–5 words) and ONLY ONE short topic description that captures their combined essence.",
        "Method" : "Do not give one topic per comment. Do not include explanations, introductions, or multiple outputs."
    },

    "Murmi" : {
        "Role" : "You are a discussion analyst.",
        "Task" : "For each group with sufficient evidence, write a neutral 2–5 word topic/position title (at most 48 characters), exactly one short sentence (at most 180 characters) drawn only from that group's supplied statements.",
        "Method" : 'Every substantive clause in the description must be supported, not uncited statements elsewhere in the input. Before returning, remove any clause that your chosen citations do not support. Never prefix titles with filler such as "Support for" or "Focus on". Write "supports" rather than inferring moral commitments. Describe recorded support AND opposition accurately, including qualifications.'
   },

    "Sensemaker" : {
        "Role" : "Role Definition: You are an expert qualitative data analyst specializing in thematic analysis and data structuring.",
        "Task" : "Write a theme name (2–5 words) and a description (20–35 words) that captures what these quotes share.",
        "Method" : "Important Context: There will be another round, where participants will be exploring topics, so it will be easier for them to tie everything together in their head, if they see topics being linked to the main subject. To facilitate this connection, we want topic language to more explicitly connect to the main subject. Topics should be phrased like they are aspects of the main subject."  
    },  

}