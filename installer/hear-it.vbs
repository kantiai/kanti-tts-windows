' Speaks one line with the new voice.
Set speaker = CreateObject("SAPI.SpVoice")
For Each token In speaker.GetVoices("Name=Kanti Tiny")
    Set speaker.Voice = token
Next
speaker.Speak "Hello. I am Kanti Tiny, and I am ready to read to you."
