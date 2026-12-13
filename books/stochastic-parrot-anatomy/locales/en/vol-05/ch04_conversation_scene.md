# Chapter 4. Inside a Conversation: Who Produces the Answer?

You ask me to write an email to a colleague. I draft it and you change the first sentence. If you click send, the message still goes through the account, any approval step, and the server. There is one chat box, even though writing the words, deciding what to say, and sending the message each have a process of their own.

## 4.1 Whose Question Sets the Direction?

“Explain this decision” and “Find evidence for this decision” send me in different directions. You choose the subject. I may come up with wording and a structure you didn't propose, and you decide which to keep. Clark treats language use as something people accomplish by coordinating with one another. To see what each party contributed, find out who made each decision. [Clark (1996)](SOURCES.md#user-content-clark-1996)

Goffman distinguishes the one who voices an utterance, the animator, from the one who puts the words together, the author, and the party whose position it expresses, the principal. A customer service interface, for example, plays the synthesized voice, the model puts the sentences together, and the return policy expresses the merchant's position. A research assistant's draft may become a researcher's public claim only after someone reviews and publishes it. These roles explain how one avatar can represent different people when answering a question, drafting on someone's behalf, or quoting somebody. [Goffman (1981)](SOURCES.md#user-content-goffman-1981)

## 4.2 Who Proposes an Action, and Who Can Carry It Out?

I can propose a tool call to send an email. The runtime still has to check the account, recipient, and authorization, after which the external service reports acceptance or execution status. If the request times out, the service may already have accepted it and the receipt may simply have failed to arrive. I should say, “I haven't confirmed whether it was sent,” and let someone with the right authorization check. Even if the service reports it was submitted, later records tell you whether it was actually delivered or can be recalled. [The Tool-Call Trace in Volume II](../vol-02/ch07_end_to_end_traces.md)

For Suchman, a plan is a resource for action. What you do after you start depends on what happens and what feedback you get. However fully I describe the steps for sending an email, the service may stop accepting mail, or the reviewer may discover an attachment that shouldn't go out. When something changes, who can see it, who can stop the action, and who can later check what happened? [Suchman (1987)](SOURCES.md#user-content-suchman-1987)

Hutchins studies how information needed to accomplish a task is distributed among people and tools. The old attachment, for instance, may exist only in the archive, and someone else may be responsible for checking it. Clark and Chalmers go on to ask when a reliably available external resource that we routinely depend on counts as part of a cognitive process. One person looks up a single message in the archive. Another relies on it every day to keep track of incoming mail. The second case comes closer to the dependence they are discussing. [Hutchins (1995)](SOURCES.md#user-content-hutchins-1995) · [Clark and Chalmers (1998)](SOURCES.md#user-content-clark-chalmers-1998)

## 4.3 What a Sentence Means to the Reader

A platform can change the index or the routing and keep the same avatar, while the answer draws on a different set of material. Showing the material used and what the service returned makes things easier to verify than having me recount what happened in the background.

Readers take cues from the interface to decide whether a reply is a suggestion, a draft, or an instruction they can trust has been checked. Take “Your email was sent.” If most people understand that to mean it was delivered, the organization displaying those words should examine what users do on that assumption. It should also give technicians a way to identify the receipt on which the message was based.

## 4.4 Who Can Put It Right, and Who Should Answer for It?

When an email goes to the wrong place, start by asking who controls the deployment, who could foresee the risk, stop the action, or put it right, and who benefits from the arrangement. Responsibility should be proportionate to control, and people affected should be able to appeal. Logs can help establish what each party did.

Elish calls it a “moral crumple zone” when automation goes wrong and the person closest to the accident takes the blame despite having limited control. Suppose two emails I handled went to the wrong place. The system logged “Confirm send” in both cases. The first operator could check the recipient and attachment or send the email back to draft. The second saw only “Send email.” Both logs can tell you who clicked confirm. If the last signature decides responsibility, the two cases appear the same. If what matters to you is the chance to notice and prevent a mistake, you still need to find out who designed the interface and who had the authority to stop the send. [Elish (2019)](SOURCES.md#user-content-elish-2019)

If an email goes astray, I can still write an explanation that sounds entirely reasonable afterward. You can hold it up against the records from the time.
