' Updates fields (contents) in the report docx and saves a PDF next to it through Word.
' Usage: cscript //nologo to_pdf.vbs <docx> <pdf>
Dim w, d
Set w = CreateObject("Word.Application")
w.Visible = False
w.DisplayAlerts = 0
Set d = w.Documents.Open(WScript.Arguments(0))
d.Fields.Update
If d.TablesOfContents.Count > 0 Then d.TablesOfContents(1).Update
d.Save
d.ExportAsFixedFormat WScript.Arguments(1), 17
d.Close False
w.Quit
WScript.Echo "ok"
